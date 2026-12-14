# Record a 15-second terminal demo GIF with charmbracelet/vhs:
#   vhs assets/demo.tape
Output assets/demo.gif
Set FontSize 16
Set Width 1100
Set Height 560
Set Theme "Catppuccin Mocha"
Set TypingSpeed 40ms

Type "harness-distill doctor --json"
Enter
Sleep 2s

Type "harness-distill benchmarks"
Enter
Sleep 3s

Type "python tests/test_offline_pipeline.py"
Enter
Sleep 3s
