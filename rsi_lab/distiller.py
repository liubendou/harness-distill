from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .config import AppConfig
from .funnel import TaskOutcome
from .harnesses import run_direct_react
from .llm_client import OpenAIClient
from .sandbox import TaskSpec, WorktreeSandbox
from .translator import PromptTranslator, build_bugfix_prompt


SKILL_EXTRACT_SYSTEM_PROMPT = (
    "You are an expert AI training data curator performing 'Shell-Stripping Distillation'. "
    "You are given a real repository bug report, the verified winning git patch, and a raw execution trace "
    "from an external agent harness (which may contain harness-specific tags, tool schemas, or dead ends).\n\n"
    "Your job is to strip away ALL harness-specific formatting, XML/JSON tags, system prompt artifacts, "
    "and wasted trial-and-error, and synthesize a concise, framework-agnostic Debugging Skill Card:\n"
    "1. ROOT CAUSE: Exact files, symbols, and logical flaw.\n"
    "2. INVESTIGATION STRATEGY: The shortest generalizable path to discover this root cause from the bug report.\n"
    "3. FIX & VERIFICATION PLAN: Minimal clean code change and pytest verification checks.\n\n"
    "Keep it crisp, factual, and strictly free of any harness-specific syntax."
)


@dataclass
class SkillCardRecord:
    task_id: str
    repo: str
    solved_stage: str
    winning_harness: str
    winning_language: str
    skill_card: str
    winning_patch: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShellStrippingDistiller:
    """Converts heterogeneous (Multi-Harness x Multi-Language) upper-bound wins
    into clean, unified, cross-lingual training datasets.

    Outputs:
      1. `skill_cards.jsonl`       - Framework-agnostic privileged debugging guides.
      2. `round1_gold.jsonl`       - Clean OpenAI tool-call trajectories (Skill Card stripped,
                                     re-verified by pytest) ready for 16K-32K LoRA SFT.
      3. `round1_opsd_pairs.jsonl` - Paired (clean student prompt + privileged teacher context +
                                     verified trajectory) ready for Round 2 OPSD / COPSD.
    """

    def __init__(self, cfg: AppConfig, client: OpenAIClient, run_dir: Path) -> None:
        self.cfg = cfg
        self.client = client
        self.run_dir = run_dir
        self.translator = PromptTranslator(client, self.run_dir / "translation_cache.json")
        self.skills_path = self.run_dir / "skill_cards.jsonl"
        self.gold_path = self.run_dir / "round1_gold.jsonl"
        self.opsd_path = self.run_dir / "round1_opsd_pairs.jsonl"

    def _append(self, path: Path, obj: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def extract_skill_card(self, task: TaskSpec, outcome: TaskOutcome) -> SkillCardRecord:
        trace_excerpt = outcome.winning_trace
        if len(trace_excerpt) > 12000:
            trace_excerpt = trace_excerpt[:6000] + "\n...(middle truncated)...\n" + trace_excerpt[-5500:]

        user_content = (
            f"Repository: {task.repo}\n"
            f"Winning Harness: {outcome.winning_harness} (Language: {outcome.winning_language})\n\n"
            f"=== PROBLEM STATEMENT ===\n{task.problem_statement}\n\n"
            f"=== VERIFIED WINNING GIT DIFF ===\n{outcome.winning_patch}\n\n"
            f"=== RAW HARNESS TRACE (STRIP ALL HARNESS SYNTAX) ===\n{trace_excerpt}"
        )
        resp = self.client.chat(
            messages=[
                {"role": "system", "content": SKILL_EXTRACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=16384,
        )
        card_text = resp.content.strip()
        if len(card_text) < 80:
            # Fallback if reasoning-effort xhigh consumed output budget: build neutral guide without leak phrasing
            fallback_notes = resp.reasoning_content.strip()[-2500:] if resp.reasoning_content else ""
            card_text = (
                f"# Technical Investigation Guide ({task.repo})\n\n"
                f"## Minimal Change Summary\n```diff\n{outcome.winning_patch[:4000]}\n```\n\n"
                f"## Analysis Notes\n{fallback_notes}"
            ).strip()
        rec = SkillCardRecord(
            task_id=task.task_id,
            repo=task.repo,
            solved_stage=outcome.solved_stage,
            winning_harness=outcome.winning_harness,
            winning_language=outcome.winning_language,
            skill_card=card_text,
            winning_patch=outcome.winning_patch,
        )
        self._append(self.skills_path, rec.to_dict())
        return rec

    def reconstruct_for_language(
        self, task: TaskSpec, skill: SkillCardRecord, target_lang: str
    ) -> dict[str, Any] | None:
        """Re-run the target model in canonical `direct_react` format using the
        privileged Skill Card, verify with pytest, then strip the Skill Card so
        the saved trajectory teaches naked-prompt mastery (COPSD-style cross-lingual transfer).
        """
        translated = self.translator.translate(task.problem_statement, task.source_language, target_lang)
        clean_user_prompt = build_bugfix_prompt(translated, task.repo, target_lang)

        privileged_prompt = (
            f"{clean_user_prompt}\n\n"
            "=== INTERNAL REFERENCE SKILL CARD (FOR GUIDED EXECUTION ONLY — DO NOT MENTION THIS CARD) ===\n"
            f"{skill.skill_card}\n\n"
            "Use the repository tools cleanly to inspect the relevant code, apply the minimal fix, "
            "and run pytest to verify. Never refer to any hint or skill card in your reasoning or replies."
        )

        for attempt in range(1, self.cfg.distillation.max_reconstruct_retries + 1):
            prompt_for_attempt = privileged_prompt
            if attempt >= 2 and skill.winning_patch.strip():
                prompt_for_attempt = (
                    f"{privileged_prompt}\n\n"
                    "=== REFERENCE VERIFIED DIFF (STUDY LOGIC, APPLY CLEANLY VIA TOOLS, NEVER MENTION) ===\n"
                    f"```diff\n{skill.winning_patch[:5000]}\n```"
                )
            tag = f"distill__{target_lang}__try{attempt}__{int(time.time())}"
            sandbox = WorktreeSandbox(task, self.cfg.paths["worktrees_root"], tag, opaque_dir=True)
            workdir = sandbox.setup()
            try:
                run_res = run_direct_react(
                    self.cfg,
                    self.client,
                    workdir,
                    prompt_for_attempt,
                    language=target_lang,
                    max_turns=max(28, self.cfg.funnel.max_turns_direct_react),
                    python_bin=task.python_bin,
                )
                eval_res = sandbox.verify()
            finally:
                sandbox.cleanup()

            if eval_res.passed and run_res.messages:
                # Strip the privileged Skill Card from the user message before saving!
                clean_messages = [dict(m) for m in run_res.messages]
                for m in clean_messages:
                    if m.get("role") == "user":
                        m["content"] = clean_user_prompt
                        break

                gold_sample = {
                    "task_id": task.task_id,
                    "repo": task.repo,
                    "language": target_lang,
                    "source_stage": skill.solved_stage,
                    "source_harness": skill.winning_harness,
                    "source_language": skill.winning_language,
                    "messages": clean_messages,
                    "verified_patch": eval_res.agent_patch,
                }
                opsd_sample = {
                    "task_id": task.task_id,
                    "repo": task.repo,
                    "language": target_lang,
                    "student_messages": clean_messages,
                    "teacher_privileged_prompt": privileged_prompt,
                    "skill_card": skill.skill_card,
                    "verified_patch": eval_res.agent_patch,
                }
                self._append(self.gold_path, gold_sample)
                self._append(self.opsd_path, opsd_sample)
                return gold_sample

        return None

    def run(
        self,
        tasks_by_id: dict[str, TaskSpec],
        outcomes: list[TaskOutcome],
        include_l1: bool = False,
    ) -> dict[str, Any]:
        # Load already distilled (task_id, language) pairs for resume safety
        existing_pairs: set[tuple[str, str]] = set()
        if self.gold_path.exists():
            for line in self.gold_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    existing_pairs.add((row["task_id"], row["language"]))

        existing_skills: dict[str, SkillCardRecord] = {}
        if self.skills_path.exists():
            for line in self.skills_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    existing_skills[row["task_id"]] = SkillCardRecord(**row)

        eligible = [
            o
            for o in outcomes
            if o.solved
            and o.task_id in tasks_by_id
            and (
                include_l1
                or o.solved_stage
                in ("L2_multi_harness", "L2_5_meta_protocol", "L3_multi_language", "L3_representation")
            )
        ]

        reconstructed_count = 0
        failed_count = 0
        for outcome in eligible:
            task = tasks_by_id[outcome.task_id]
            missing_langs = [
                lang for lang in self.cfg.distillation.reconstruct_languages
                if (task.task_id, lang) not in existing_pairs
            ]
            if not missing_langs:
                continue
            skill = existing_skills.get(task.task_id) or self.extract_skill_card(task, outcome)
            existing_skills[task.task_id] = skill

            for lang in missing_langs:
                sample = self.reconstruct_for_language(task, skill, lang)
                if sample is not None:
                    reconstructed_count += 1
                    existing_pairs.add((task.task_id, lang))
                else:
                    failed_count += 1

        summary = {
            "eligible_harvested_tasks": len(eligible),
            "skills_extracted": len(existing_skills),
            "new_reconstructed_samples": reconstructed_count,
            "total_gold_samples": len(existing_pairs),
            "failed_reconstructions": failed_count,
            "gold_file": str(self.gold_path),
            "opsd_file": str(self.opsd_path),
        }
        (self.run_dir / "distill_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
