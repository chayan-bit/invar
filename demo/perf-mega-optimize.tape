# Parallel normal-form VM + 12.8 KB direct-mold native AOT demo
# (vhs demo/perf-mega-optimize.tape with target/release/invar on PATH)
Output demo/perf-mega-optimize.gif
Set Shell bash
Set FontSize 15
Set Width 1400
Set Height 780
Set TypingSpeed 15ms

Hide
Type "export PS1='$ ' && cd demo && P=perf-mega-optimize.inv && F='--fuel 200000000' && rm -f /tmp/kadane_demo && clear" Enter
Sleep 500ms
Show

Type "# 1,048,576-element Kadane loop (main cpu-par-8 took 4.00s; native binary was 4.45 MB):" Enter
Type "cat $P" Enter
Sleep 1.5s

Type "# Compiled flat-register normal-form VM across 8 workers (182x faster than main):" Enter
Type "time invar run $P --engine cpu-parallel --workers 8 $F --format json" Enter
Wait+Screen@20s /real/
Sleep 1.5s

Type "# Native AOT build (cached 37 KB no_std host + direct mold-unwrapped link):" Enter
Type "time invar build $P --target native --output /tmp/kadane_demo && ls -lh /tmp/kadane_demo" Enter
Wait+Screen@20s /kadane_demo/
Sleep 1.5s

Type "# Execute the 12.8 KB native binary (inline register fuel + FastArray IR):" Enter
Type "time /tmp/kadane_demo 200000000 && rm -f /tmp/kadane_demo" Enter
Wait+Screen@20s /real/
Sleep 3s
