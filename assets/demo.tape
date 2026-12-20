# Record a 15-second terminal demo GIF with charmbracelet/vhs:
#   vhs assets/demo.tape
Output assets/demo.gif
Set FontSize 16
Set Width 1100
Set Height 580
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Type "harness-distill doctor --offline --json"
Enter
Sleep 2s

Type "harness-distill quickstart"
Enter
Sleep 3s

Type "harness-distill vram-plan --vram-gb 8"
Enter
Sleep 2.5s

Type "pytest -v"
Enter
Sleep 3s
