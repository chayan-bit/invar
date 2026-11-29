Output demo/perf-wave2-aggressive.gif
Set Shell "bash"
Set FontSize 15
Set Width 1040
Set Height 540
Set Padding 16
Set Theme "Catppuccin Mocha"
Set TypingSpeed 18ms

Hide
Type "export PATH=$PWD/target/release:$PATH; clear"
Enter
Sleep 400ms
Show

Type "# Wave 2 Aggressive Performance Demo (invar release, native AOT + SIMD + MIR + ref)"
Enter
Sleep 500ms

Type "# 1) 16.78M-element (2^24) Kadane via unboxed SIMD parallel kernel (was 2,741 ms in Wave 1):"
Enter
Type "time invar run demo/perf-wave2-aggressive.inv --engine cpu-parallel --workers 8 --fuel 400000000"
Enter
Sleep 1500ms

Type "# 2) 16.78M-element (2^24) Kadane via native AOT with FastSlot cache & fuel hoisting:"
Enter
Type "invar build demo/perf-wave2-aggressive.inv --target native --output /tmp/invar-w2-kadane && time /tmp/invar-w2-kadane 400000000"
Enter
Sleep 1800ms

Type "# 3) 1.05M-element (2^20) stateful non-law loop via unboxed MIR register VM (3.0x faster):"
Enter
Type "time invar run demo/perf-wave2-mir.inv --engine auto --fuel 200000000"
Enter
Sleep 1200ms

Type "# 4) Same 1.05M-element loop via independent AST reference evaluator (fast_for, ~8x faster):"
Enter
Type "time invar run demo/perf-wave2-mir.inv --engine reference --fuel 200000000"
Enter
Sleep 2000ms
