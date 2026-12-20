from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import AppConfig
from .harnesses import HarnessRunResult, run_direct_react, run_harness
from .llm_client import OpenAIClient
from .sandbox import EvalResult, TaskSpec, WorktreeSandbox
from .translator import PromptTranslator, build_bugfix_prompt


@dataclass
class TrialRecord:
    task_id: str
    stage: str  # L1_baseline | L2_multi_harness | L3_multi_language
    harness: str
    language: str
    passed: bool
    cheating_detected: bool
    duration_sec: float
    turns: int
    agent_patch: str
    modified_files: list[str]
    raw_trace: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    test_stdout: str = ""
    test_stderr: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskOutcome:
    task_id: str
    repo: str
    solved: bool
    solved_stage: str  # L1_baseline | L2_multi_harness | L3_multi_language | unsolved
    winning_harness: str
    winning_language: str
    winning_patch: str
    winning_trace: str
    trials_run: int
    total_duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


META_PROTOCOL_PROMPTS: dict[str, str] = {
    "repro_first": (
        "PROTOCOL: REPRODUCTION-FIRST DEBUGGING.\n"
        "1. Do NOT call `edit_file` until you have first executed a tiny, standalone failing reproduction "
        "(via `run_shell` or running the exact relevant test) that directly observes the bug.\n"
        "2. Inspect the exact failing frame/function, change the minimum possible lines, then re-run that "
        "exact reproduction and the relevant test file to prove it passes."
    ),
    "three_hypotheses": (
        "PROTOCOL: COMPETING-HYPOTHESIS FALSIFICATION.\n"
        "1. Before editing any file, write down 3 distinct, mutually exclusive hypotheses for the root cause.\n"
        "2. Use read/search/shell probes to actively falsify 2 of them with concrete evidence.\n"
        "3. Only edit code once a single hypothesis survives falsification, then verify with relevant tests."
    ),
}

META_SYNTH_SYSTEM_PROMPT = (
    "You are a principal debugging strategist designing a one-off, 5-bullet troubleshooting protocol "
    "for a stubborn repository bug that defeated standard coding agents. "
    "Do NOT guess specific line numbers or write the patch. Output ONLY a crisp 5-bullet protocol "
    "(e.g. invariant checks, call-graph order, differential probing, or edge-case traps to verify first) "
    "that steers an engineer away from the failed paths below."
)


class CascadeFunnelRunner:
    """3-stage Multi-Harness x Multi-Language Upper-Bound Harvesting Funnel.

    - L1: Default lightweight harness + default language (filters already-solved easy tasks).
    - L2: Multi-Harness Arena on L1 failures (dsh, pi, opencode, codex, claude_code).
    - L3: Multi-Language Rotation on L2 failures (zh, ja, ru, de, ...) with top-performing harnesses.

    Supports full crash-safe resume via `trials.jsonl` and `outcomes.jsonl`.
    """

    def __init__(self, cfg: AppConfig, client: OpenAIClient, run_dir: Path) -> None:
        self.cfg = cfg
        self.client = client
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trials_path = self.run_dir / "trials.jsonl"
        self.outcomes_path = self.run_dir / "outcomes.jsonl"
        self.translator = PromptTranslator(client, self.run_dir / "translation_cache.json")
        self.harness_wins: Counter[str] = Counter()
        self.harness_trials: Counter[str] = Counter()
        self.harness_consec_fails: Counter[str] = Counter()

    def _load_completed_task_ids(self) -> dict[str, TaskOutcome]:
        done: dict[str, TaskOutcome] = {}
        if not self.outcomes_path.exists():
            return done
        for line in self.outcomes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            outcome = TaskOutcome(**row)
            done[outcome.task_id] = outcome
            if outcome.solved and outcome.winning_harness:
                self.harness_wins[outcome.winning_harness] += 1
        return done

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _enabled_harnesses(self, candidates: list[str]) -> list[str]:
        out: list[str] = []
        for h in candidates:
            hcfg = self.cfg.harnesses.get(h)
            if hcfg and hcfg.get("enabled", False):
                out.append(h)
        return out

    def _execute_trial_in_sandbox(
        self, task: TaskSpec, stage: str, harness: str, language: str, prompt: str
    ) -> TrialRecord:
        tag = f"{stage}__{harness}__{language}__{int(time.time())}"
        sandbox = WorktreeSandbox(task, self.cfg.paths["worktrees_root"], tag)
        workdir = sandbox.setup()
        try:
            run_res: HarnessRunResult = run_harness(
                self.cfg, self.client, harness, workdir, prompt, language, python_bin=task.python_bin
            )
            eval_res: EvalResult = sandbox.verify()
        finally:
            sandbox.cleanup()

        rec = TrialRecord(
            task_id=task.task_id,
            stage=stage,
            harness=harness,
            language=language,
            passed=eval_res.passed,
            cheating_detected=eval_res.cheating_detected,
            duration_sec=round(run_res.duration_sec + eval_res.duration_sec, 2),
            turns=run_res.turns,
            agent_patch=eval_res.agent_patch,
            modified_files=eval_res.modified_files,
            raw_trace=run_res.raw_trace,
            messages=run_res.messages,
            test_stdout=eval_res.test_stdout,
            test_stderr=(eval_res.test_stderr + ("\n" + eval_res.cheating_reason if eval_res.cheating_reason else "")).strip(),
            error=run_res.error,
        )
        self._append_jsonl(self.trials_path, rec.to_dict())
        return rec

    def _record_harness_result(self, harness: str, passed: bool) -> None:
        self.harness_trials[harness] += 1
        if passed:
            self.harness_wins[harness] += 1
            self.harness_consec_fails[harness] = 0
        else:
            self.harness_consec_fails[harness] += 1

    def _order_l2_harnesses(self, l2_pool: list[str]) -> list[str]:
        if not getattr(self.cfg.funnel, "l2_dynamic_order", False):
            return list(l2_pool)
        orig_rank = {h: i for i, h in enumerate(l2_pool)}

        def _score(h: str) -> tuple[float, int]:
            wins = self.harness_wins[h]
            trials = self.harness_trials[h]
            streak = min(self.harness_consec_fails[h], 5)
            # Smoothed win rate with gentle penalty for consecutive failures; config order breaks ties
            rate = (wins + 0.5) / (trials + 1.5) - 0.08 * streak
            return (-round(rate, 4), orig_rank[h])

        return sorted(l2_pool, key=_score)

    def _synthesize_meta_protocol(self, task: TaskSpec, failed_summary: str) -> str:
        resp = self.client.chat(
            messages=[
                {"role": "system", "content": META_SYNTH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Repository: {task.repo}\n\n"
                        f"=== BUG SUMMARY ===\n{task.problem_statement[:3000]}\n\n"
                        f"=== PRIOR FAILED ATTEMPTS ===\n{failed_summary}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=2048,
        )
        return resp.content.strip() or META_PROTOCOL_PROMPTS["three_hypotheses"]

    def _execute_protocol_trial(
        self, task: TaskSpec, proto_name: str, protocol_text: str, base_prompt: str, language: str
    ) -> TrialRecord:
        tag = f"L2_5__{proto_name}__{int(time.time())}"
        sandbox = WorktreeSandbox(task, self.cfg.paths["worktrees_root"], tag, opaque_dir=True)
        workdir = sandbox.setup()
        sys_prompt = f"{self.cfg.distillation.target_system_prompt}\n\n{protocol_text}"
        try:
            run_res = run_direct_react(
                self.cfg,
                self.client,
                workdir,
                base_prompt,
                language=language,
                system_prompt=sys_prompt,
                max_turns=max(24, self.cfg.funnel.max_turns_direct_react),
                python_bin=task.python_bin,
            )
            eval_res = sandbox.verify()
        finally:
            sandbox.cleanup()

        rec = TrialRecord(
            task_id=task.task_id,
            stage="L2_5_meta_protocol",
            harness=f"meta:{proto_name}",
            language=language,
            passed=eval_res.passed,
            cheating_detected=eval_res.cheating_detected,
            duration_sec=round(run_res.duration_sec + eval_res.duration_sec, 2),
            turns=run_res.turns,
            agent_patch=eval_res.agent_patch,
            modified_files=eval_res.modified_files,
            raw_trace=run_res.raw_trace,
            messages=run_res.messages,
            test_stdout=eval_res.test_stdout,
            test_stderr=(eval_res.test_stderr + ("\n" + eval_res.cheating_reason if eval_res.cheating_reason else "")).strip(),
            error=run_res.error,
        )
        self._append_jsonl(self.trials_path, rec.to_dict())
        return rec

    def _pick_l3_harnesses(self, l2_harnesses: list[str]) -> list[str]:
        k = self.cfg.funnel.l3_harnesses_top_k
        ranked = sorted(l2_harnesses, key=lambda h: self.harness_wins[h], reverse=True)
        return ranked[:k] if ranked else [self.cfg.funnel.l1_harness]

    def run_task(self, task: TaskSpec) -> TaskOutcome:
        t0 = time.monotonic()
        trials_run = 0
        fcfg = self.cfg.funnel

        # L1: Baseline single harness + default language
        l1_lang = fcfg.l1_language
        l1_text = self.translator.translate(task.problem_statement, task.source_language, l1_lang)
        l1_prompt = build_bugfix_prompt(l1_text, task.repo, l1_lang)
        rec = self._execute_trial_in_sandbox(task, "L1_baseline", fcfg.l1_harness, l1_lang, l1_prompt)
        trials_run += 1
        if rec.passed:
            outcome = TaskOutcome(
                task_id=task.task_id,
                repo=task.repo,
                solved=True,
                solved_stage="L1_baseline",
                winning_harness=rec.harness,
                winning_language=rec.language,
                winning_patch=rec.agent_patch,
                winning_trace=rec.raw_trace,
                trials_run=trials_run,
                total_duration_sec=round(time.monotonic() - t0, 2),
            )
            self._append_jsonl(self.outcomes_path, outcome.to_dict())
            return outcome

        # L2: Multi-Harness Arena on same language (optionally dynamically ordered by win-rate)
        l2_pool = self._order_l2_harnesses(self._enabled_harnesses(fcfg.l2_harnesses))
        fail_notes = [f"- L1 direct_react: turns={rec.turns}, err={rec.error[:120] or 'tests_failed'}"]
        for harness in l2_pool:
            rec = self._execute_trial_in_sandbox(task, "L2_multi_harness", harness, l1_lang, l1_prompt)
            trials_run += 1
            self._record_harness_result(harness, rec.passed)
            if rec.passed:
                outcome = TaskOutcome(
                    task_id=task.task_id,
                    repo=task.repo,
                    solved=True,
                    solved_stage="L2_multi_harness",
                    winning_harness=rec.harness,
                    winning_language=rec.language,
                    winning_patch=rec.agent_patch,
                    winning_trace=rec.raw_trace,
                    trials_run=trials_run,
                    total_duration_sec=round(time.monotonic() - t0, 2),
                )
                self._append_jsonl(self.outcomes_path, outcome.to_dict())
                return outcome
            fail_notes.append(f"- L2 {harness}: turns={rec.turns}, err={rec.error[:120] or 'tests_failed'}")

        # L2.5: Dynamic Meta-Protocol Synthesis (Double-Helix weight <-> harness co-evolution)
        for proto in getattr(fcfg, "l2_5_protocols", []) or []:
            if proto == "meta_custom":
                proto_text = self._synthesize_meta_protocol(task, "\n".join(fail_notes))
            elif proto in META_PROTOCOL_PROMPTS:
                proto_text = META_PROTOCOL_PROMPTS[proto]
            else:
                continue
            rec = self._execute_protocol_trial(task, proto, proto_text, l1_prompt, l1_lang)
            trials_run += 1
            if rec.passed:
                outcome = TaskOutcome(
                    task_id=task.task_id,
                    repo=task.repo,
                    solved=True,
                    solved_stage="L2_5_meta_protocol",
                    winning_harness=rec.harness,
                    winning_language=rec.language,
                    winning_patch=rec.agent_patch,
                    winning_trace=rec.raw_trace,
                    trials_run=trials_run,
                    total_duration_sec=round(time.monotonic() - t0, 2),
                )
                self._append_jsonl(self.outcomes_path, outcome.to_dict())
                return outcome
            fail_notes.append(f"- L2.5 meta:{proto}: turns={rec.turns}, err={rec.error[:120] or 'tests_failed'}")

        # L3a: Multi-Language Rotation with top-K harnesses
        l3_harnesses = self._pick_l3_harnesses(l2_pool)
        for lang in fcfg.l3_languages:
            if lang == l1_lang:
                continue
            translated = self.translator.translate(task.problem_statement, task.source_language, lang)
            lang_prompt = build_bugfix_prompt(translated, task.repo, lang)
            for harness in l3_harnesses:
                rec = self._execute_trial_in_sandbox(task, "L3_multi_language", harness, lang, lang_prompt)
                trials_run += 1
                self._record_harness_result(harness, rec.passed)
                if rec.passed:
                    outcome = TaskOutcome(
                        task_id=task.task_id,
                        repo=task.repo,
                        solved=True,
                        solved_stage="L3_multi_language",
                        winning_harness=rec.harness,
                        winning_language=rec.language,
                        winning_patch=rec.agent_patch,
                        winning_trace=rec.raw_trace,
                        trials_run=trials_run,
                        total_duration_sec=round(time.monotonic() - t0, 2),
                    )
                    self._append_jsonl(self.outcomes_path, outcome.to_dict())
                    return outcome

        # L3b: Structural Representation Rotation (invariant / pseudocode / socratic)
        for mode in getattr(fcfg, "l3_representations", []) or []:
            try:
                rotated = self.translator.rotate_representation(task.problem_statement, mode)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"[funnel] representation rotation '{mode}' failed for {task.task_id}: {exc}")
                continue
            repr_prompt = build_bugfix_prompt(rotated, task.repo, l1_lang)
            rec = self._execute_trial_in_sandbox(
                task, "L3_representation", fcfg.l1_harness, f"repr:{mode}", repr_prompt
            )
            trials_run += 1
            if rec.passed:
                outcome = TaskOutcome(
                    task_id=task.task_id,
                    repo=task.repo,
                    solved=True,
                    solved_stage="L3_representation",
                    winning_harness=rec.harness,
                    winning_language=rec.language,
                    winning_patch=rec.agent_patch,
                    winning_trace=rec.raw_trace,
                    trials_run=trials_run,
                    total_duration_sec=round(time.monotonic() - t0, 2),
                )
                self._append_jsonl(self.outcomes_path, outcome.to_dict())
                return outcome

        outcome = TaskOutcome(
            task_id=task.task_id,
            repo=task.repo,
            solved=False,
            solved_stage="unsolved",
            winning_harness="",
            winning_language="",
            winning_patch="",
            winning_trace="",
            trials_run=trials_run,
            total_duration_sec=round(time.monotonic() - t0, 2),
        )
        self._append_jsonl(self.outcomes_path, outcome.to_dict())
        return outcome

    def run_all(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        completed = self._load_completed_task_ids()
        outcomes: list[TaskOutcome] = []
        for task in tasks:
            if task.task_id in completed:
                outcomes.append(completed[task.task_id])
                continue
            outcomes.append(self.run_task(task))

        summary = summarize_outcomes(outcomes)
        (self.run_dir / "funnel_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


def summarize_outcomes(outcomes: list[TaskOutcome]) -> dict[str, Any]:
    total = len(outcomes)
    by_stage = Counter(o.solved_stage for o in outcomes)
    by_harness = Counter(o.winning_harness for o in outcomes if o.solved)
    by_lang = Counter(o.winning_language for o in outcomes if o.solved)
    l1 = by_stage["L1_baseline"]
    l2 = by_stage["L2_multi_harness"]
    l25 = by_stage["L2_5_meta_protocol"]
    l3 = by_stage["L3_multi_language"]
    l3r = by_stage["L3_representation"]
    solved = l1 + l2 + l25 + l3 + l3r
    return {
        "total_tasks": total,
        "total_solved": solved,
        "solve_rate": round(solved / total, 4) if total else 0.0,
        "l1_baseline_solved": l1,
        "l2_multi_harness_recovered": l2,
        "l2_5_meta_protocol_recovered": l25,
        "l3_multi_language_recovered": l3,
        "l3_representation_recovered": l3r,
        "upper_bound_harvested_for_distillation": l2 + l25 + l3 + l3r,
        "unsolved": by_stage["unsolved"],
        "wins_by_harness": dict(by_harness),
        "wins_by_language": dict(by_lang),
    }
