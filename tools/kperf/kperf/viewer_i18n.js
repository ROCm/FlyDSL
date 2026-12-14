"use strict";
/* Report presentation translations. Trace data, source files, and formula results stay intact. */
const KPERF_I18N = (() => {
  const languageKey = 'kperf.language';
  const requestedLanguage = new URL(location.href).searchParams.get('lang');
  let savedLanguage;
  try { savedLanguage = localStorage.getItem(languageKey); } catch (_) {}
  const lang = [requestedLanguage, savedLanguage, 'zh'].find(value => value === 'en' || value === 'zh');
  const originalFillText = CanvasRenderingContext2D.prototype.fillText;
  const pairs = [
    ['显示 FlyDSL KTRACE 的 mark 和 range', 'Show FlyDSL KTRACE marks and ranges'],
    ['KTRACE 标记', 'KTRACE marks'],
    ['时间已换算到本次 ATT 的 cycle 轴；位置是 KTRACE 原始记录。经核对匹配的事件高亮对应的 ATT wave 行；其他事件可能在当前视图的目标 CU 之外，只显示全局时间标记。range 的 cycles 是按 shader clock 频率估算。',
      'Times are mapped onto this ATT cycle axis. Locations come from KTRACE. Verified matches highlight the corresponding ATT wave row; other events may be outside the target CU of this view and appear only as global time marks. Range cycles are estimated using the shader clock frequency.'],
    ['开始 cycle', 'Start cycle'], ['结束 cycle', 'End cycle'],
    ['个 mark / range', 'marks / ranges'],
    ['开始', 'Start'],
    ['第一个「shader clock ↔ 实时钟」采样点，', 'first shader clock ↔ realtime sample; '],
    ['rocprofv3 给这个 SE 打的', 'rocprofv3 recorded this SE’s '],
    ['host 的时间戳是系统 ns 时钟，和 shader clock 在数据里没有共同参考点。', 'Host timestamps use a system ns clock with no shared reference point in this data. '],
    ['注意这次只 trace 了', 'Only '],
    ['个 SE，别的 SE 上可能有更早启动 / 更晚结束的 wave，真实区间只会比这更宽', 'SEs were traced; waves on other SEs may start earlier or end later, widening this interval'],
    ['选中的 SE 上都启用的编号最小的 CU', 'lowest CU ID active on every selected SE'],
    ['选中的 SE 没有共同启用的 CU，取启用它的 SE 最多的那个', 'No CU ID is active on every selected SE; using the ID active on the most SEs'],
    ['一格一个 CU 位置；有颜色 = 有 wave 跑过，白框 = 时间线上显示的那个，斜纹 = 这个 SE 没有启用的位置，虚线框 = 还不知道', 'one cell per CU position; color = waves ran there, white outline = current timeline, stripes = inactive CU, dashed = unknown'],
    ['每个节点是一次被 trace 的 kernel launch（节点里是第几次，下面是用时），箭头是执行顺序。', 'Each node is a traced kernel launch (launch number inside and duration below). Arrows show execution order. '],
    ['鼠标放上去看详情，单击切换到那一次。', 'Hover for details; click to select that launch. '],
    ['种框架自己的 kernel（共', 'framework kernels (' ],
    ['次），没有 trace。', 'launches), which were not traced.'],
    ['被 trace 的 SE 的全部 CU', 'all CUs of traced SEs'],
    ['这次 dispatch 的 wave 落在哪', 'Where this dispatch’s waves ran'],
    ['在时间线上单击一个色块，或在左侧汇编里单击一行，查看这条指令。', 'Click a timeline block or an assembly row to inspect an instruction.'],
    ['单击汇编行：时间线对齐到这条指令的出现位置；再次单击 /', 'Click an assembly row: align the timeline to that occurrence; click again or use'],
    ['跳到下一次 / 上一次出现', 'to move to the next / previous occurrence'],
    ['单击时间线色块：汇编定位到对应行，并画出它的依赖线', 'Click a timeline block: locate the assembly row and show dependencies'],
    ['双击色块：放大到该指令', 'Double click a block: zoom to that instruction'],
    ['标记点', 'Mark points'], ['单击一行跳到那里', 'click a row to jump there'],
    ['名字', 'Name'], ['距第一个点', 'From first point'], ['最晚的 wave', 'Last wave'],
    ['host 的发射时刻只能定到一个区间，上界就是“第一个 wave 启动”；详见“执行图”页的时间基准表', 'Host launch time is an interval bounded above by the first wave start; see the execution graph time origin table'],
    ['第一个 workgroup 里软件下标 0 的那个 wave 发出的第一条指令', 'First instruction issued by software wave 0 of the first threadblock'],
    ['区间', 'Intervals'], ['从前一个点最早到达，到后一个点最早 / 最晚到达', 'from the earliest arrival at one point to the earliest / latest arrival at the next'],
    ['从', 'From'], ['到最晚的 wave', 'To last wave'], ['只看这段', 'Zoom to interval'], ['自选：从', 'Custom: from'],
    ['这次 dispatch 的边界：占用记录里第一个 wave 启动、最后一个 wave 结束。', 'Dispatch boundaries are the first wave start and last wave end in occupancy records.'],
    ['代码行标记：在汇编里选中一行，到“指令详情”页点“在这一行加标记”。', 'To mark a code line, select it in assembly and choose Add mark on this line in Instruction details.'],
    ['每个 wave 第一次执行到这一行的时刻会标在时间线上，', 'The first execution of that line in every wave is marked on the timeline. '],
    ['这里给出最早 / 最晚的 wave 和标记之间的 cycles。', 'This tab shows the earliest / latest wave and the cycles between marks. '],
    ['标记记在这个浏览器里（localStorage），不改 kernel、不用重跑：', 'Marks are stored in this browser (localStorage); no kernel change or rerun is needed. '],
    ['真机 trace 给每条指令都记了时刻和源码行，任何一行都能当标记。', 'The trace records time and source line for every instruction, so any line can be marked.'],
    ['排序：', 'Sort: '], ['总 cycles', 'Total cycles'], ['总 stall', 'Total stall'], ['总 idle', 'Total idle'],
    ['本视图所有被 trace 的 wave；cycles / stall 是 rocprofv3 的 Latency / Stall；单击跳到该指令', 'All traced waves in this view; cycles / stall are rocprofv3 Latency / Stall. Click to jump to an instruction.'],
    ['按助记符', 'By mnemonic'], ['按汇编行', 'By assembly line'], ['助记符', 'Mnemonic'], ['汇编行数', 'Assembly lines'],
    ['占比', 'Share'], ['stall 占比', 'Stall share'], ['平均 cycles', 'Mean cycles'], ['平均 stall', 'Mean stall'],
    ['一条指令占的 cycles = 发射段（rocprofv3 的 Latency − Stall）；MFMA 取它在 matrix 管线里的 cycles（指令表）。', 'Occupied cycles are issue duration (rocprofv3 Latency − Stall); MFMA uses matrix pipeline cycles from the instruction table. '],
    ['各类占的是不同资源，会同时发生', 'Classes use different hardware resources and may overlap'],
    ['（MFMA 在 matrix 管线里跑的 16 个 cycle 期间，wave 照样在发 ds_read / buffer_load），', ' (a wave may issue ds_read / buffer_load while MFMA runs in the matrix pipeline), '],
    ['所以各列加起来会大于范围长度。想要“每个 cycle 只算一次”的口径，上面切到第二项。', 'so class totals can exceed the range length. Choose the second method to count each cycle once.'],
    ['一条指令占的时间段和上面一样，但', 'The occupied intervals are unchanged, but '],
    ['每个 cycle 只算一次', 'each cycle is counted once'], ['同一时刻有好几类在占用时，只算图例里', 'When several classes are active, the cycle goes to the'],
    ['最靠左', 'leftmost'], ['的那一类', 'class in the legend'],
    ['所以各列加起来 ≤ 范围长度，剩下的是“没有指令占用”。', 'Thus class totals do not exceed the range length; the remainder has no active instruction.'],
    ['matrix core（', 'Matrix core (' ], ['利用率', 'utilization'],
    ['整次 dispatch，不随上面的“当前视窗”变', 'entire dispatch; unaffected by Current window'],
    ['管线忙 ÷（第一条', 'pipeline busy ÷ (first'], ['开始执行', 'starts execution'], ['执行完', 'finishes execution'],
    ['管线忙 ÷（第一个 wave 启动 → 最后一个 wave 结束）', 'pipeline busy ÷ (first wave start → last wave end)'],
    ['②的分母比①多出 prologue 和 epilogue，所以', 'The denominator of ② includes prologue and epilogue, so '],
    ['分母都按管线数折算（一个 SIMD 一条 matrix 管线，一个 CU 四条）。', 'Both denominators account for one matrix pipeline per SIMD, four per CU. '],
    ['这段里从开头到第一条', 'from wave start to the first'], ['最后一条执行完到结尾', 'from the final MFMA to wave end'],
    ['被 trace 的 CU', 'Traced CU'], ['的每个 SIMD', 'per SIMD'],
    ['管线忙', 'Pipeline busy'], ['繁忙窗口内', 'active window'], ['整个 wave 窗口', 'full wave window'],
    ['可视排序', 'visual sort'], ['合计（按 cycle 加权）', 'Total (weighted by cycles)'],
    ['指令级、精确：每条', 'Instruction level and exact: each'],
    ['占管线的 cycles 来自指令周期表（已用 trace 核对），', 'pipeline cycles come from the instruction table, checked against the trace; '],
    ['wave 窗口来自这个 SIMD 上第一个 wave 启动 / 最后一个 wave 结束。', 'the wave window spans the first wave start to last wave end on this SIMD.'],
    ['每个 CU', 'Per CU'], ['被 trace 的', 'traced'], ['整机', 'whole GPU'],
    ['要全覆盖用 --se all 重跑', 'rerun with --se all for full coverage'],
    ['这一张来自', 'This table uses'], ['trace 自带的计数器流', 'the counter stream in the trace'],
    ['硬件按 CU 数', 'counted per CU in hardware'], ['一个采样', 'one sample'],
    ['所以每个 CU 都有，不只被 trace 的那个；', 'so it includes every CU, beyond the instruction traced CU; '],
    ['第一条 / 最后一条', 'The first / last'], ['的时刻精度就是一个采样周期。', 'time has one sample period of precision.'],
    ['核对：被 trace 的', 'Cross check: traced'], ['指令级算出来管线忙', 'instruction stream busy cycles'],
    ['计数器流数出来', 'counter stream busy cycles'],
    ['整体（按 cycle 加权，不是把各 CU 的百分比平均）：', 'Overall (weighted by cycles rather than averaging CU percentages): '],
    ['两个口径差', 'The difference between methods is'], ['差的就是 prologue + epilogue：', 'from prologue + epilogue: '],
    ['占 wave 窗口的', 'of the wave window'], ['平均', 'mean'],
    ['繁忙窗口里还有', 'In the active window, '], ['的 matrix 管线空着', 'of the matrix pipeline is idle'],
    ['这部分是', 'These are'], ['之间的空隙', 'gaps between'],
    ['等 LDS / 访存、barrier、发射不过来', 'waiting for LDS / memory, a barrier, or issue bandwidth'],
    ['放大时间线看哪一类在那儿就知道卡在什么上', 'zoom in to see which instruction class occupies those gaps'],
    ['CU 之间：', 'Across CUs: '], ['各 CU 拿到的 wave 数不一样', 'Wave counts differ among CUs'],
    ['拿得少的那些 CU 会早早空转，', 'CUs with fewer waves become idle sooner, '],
    ['这会直接压低它们的口径②。', 'directly lowering their method ② utilization.'],
    ['它属于哪个 workgroup、是这个 workgroup 的第几个 wave', 'its threadblock and wave index within that threadblock'],
    ['本槽第几个', 'Slot occurrence'], ['tg#（threadgroup，本 CU 启动序号）', 'tg# (threadblock launch order on this CU)'],
    ['workgroup 内的 wave 下标', 'Wave index within threadblock'], ['指令数', 'Instruction count'],
    ['「硬件 wave 槽」是 SIMD 上的槽位号（rocprofv3 给的），一个槽先后能跑好几个 wave。', 'A hardware wave slot is a SIMD slot ID supplied by rocprofv3. Several waves can use the same slot in sequence. '],
    ['「tg#」是这个 CU 上第几个启动的 threadgroup（workgroup；', 'tg# is the threadblock launch order on this CU (' ],
    ['不是 grid 里的 blockIdx', 'not grid blockIdx'],
    [' —— trace 里没有 block 号，见“说明”页）；时间线上的 wave 标签 ', '; grid block IDs are unavailable in ATT, as described in Guide). Timeline wave labels '],
    [' 用的就是它。「workgroup 内的 wave 下标」是软件意义上的 wave 下标：用一个探针 kernel 核对过（196 个 wave 零反例，做法见工具目录的 ITERATION.md）。', 'use this order. The wave index within a threadblock is a software index, checked with a probe kernel (196 waves with no mismatches; see ITERATION.md).'],
    ['的身份', 'identity'], ['寄存器 / LDS', 'Registers / LDS'], ['线程', 'threads'], ['条指令', 'instructions'],
    ['这次 trace 的时间戳不全是 4 的倍数。', 'Some trace timestamps are not multiples of four.'],
    ['wave 在 workgroup 内的下标：', 'Wave index within threadblocks: '],
    ['个 workgroup 里有', 'threadblocks include'], ['个最早启动的那个 wave 有并列，', 'ties for earliest starting wave; '],
    ['下标按“启动时刻 + SIMD 号”排（而不是按实测的 SIMD 轮转规律）。', 'indices use start time and SIMD ID instead of the measured SIMD rotation pattern.'],
    ['rocprofv3 的 code.json 每行的 Hit / Latency / Stall / Idle 和逐 wave 指令流逐行相加一致', 'rocprofv3 code.json per-line Hit / Latency / Stall / Idle totals agree with the wave instruction streams'],
    ['解码器给出的', 'The decoder provided'], ['条 s_waitcnt 依赖，全部和计数器重放（vmcnt / lgkmcnt）逐条一致', 's_waitcnt dependencies, all matching vmcnt / lgkmcnt counter replay'],
    ['次 barrier：同组的 wave 都在同一个 quad-cycle 离开（workgroup 分组成立）', 'barrier events: waves in each threadblock leave in the same quad-cycle'],
    ['指令表', 'instruction table'], ['trace 里同一 SIMD 相邻两条的发射间隔众数', 'modal issue spacing of adjacent instructions on the same SIMD'],
    ['最小', 'minimum'], ['每个 kernel 的第', 'each kernel, launches'], ['序号', 'index'],
    ['每个 SE', 'each SE'], ['个位置里启用', 'active positions out of'],
    ['当前：', 'Current: '], ['每 ', 'every '],
    ['宽 ', 'width '], ['指令', 'Instruction'], ['被 trace', 'traced'],
    ['做 thread trace 的那一遍', 'thread trace pass'], ['epilogue 占', 'epilogue occupies'],
    ['放大到这条指令', 'Zoom to this instruction'],
    ['寄存器 / LDS', 'Registers / LDS'],
    ['行 #', 'line #'], ['从上到下', 'top to bottom'],
    ['在这一行加标记', 'Add mark on this line'], ['取消标记', 'Remove mark'],
    ['已标记为', 'Marked as'], ['看完整上下文 ↗', 'View full context ↗'],
    ['显示整次运行 (快捷键 0)', 'Show the full run (shortcut 0)'],
    ['回到上一个视图 (Backspace)', 'Return to the previous view (Backspace)'],
    ['放大 (+)', 'Zoom in (+)'], ['缩小 (-)', 'Zoom out (-)'],
    ['rocprofv3 的 Dispatch_Id', 'rocprofv3 Dispatch_Id'],
    ['rocprofv3 写的 code.json：这次 dispatch 所有被 trace 的 SE 合计', 'rocprofv3 code.json total across all traced SEs in this dispatch'],
    ['在时间线上标出每个 wave 第一次执行到这一行的时刻；“标记”页里可以量两个标记之间的 cycles', 'Mark the first time each wave executes this line on the timeline; measure intervals in the Marks tab'],
    ['右侧弹出整个文件，可以上下翻；换一条指令时高亮会跟着走', 'Open the full source file; the highlight follows the selected instruction'],
    ['在右侧源码面板里打开整个文件', 'Open the full file in the source panel'],
    ['MFMA 的管线 cycles（指令表周期数）÷ 范围长度', 'MFMA matrix pipeline cycles from the instruction table divided by the range length'],
    ['rocprofv3 的 Stall 合计', 'Total Stall from rocprofv3'],
    ['wave 在这个 SIMD 上的生存时间合计 ÷ 范围长度 = 平均同时有几个 wave', 'Total wave lifetime on this SIMD divided by range length = mean concurrent waves'],
    ['管线忙 ÷ (第一条 → 最后一条执行完) ÷ 管线数', 'Pipeline busy cycles divided by active window and pipeline count'],
    ['管线忙 ÷ (第一个 wave 启动 → 最后一个 wave 结束) ÷ 管线数', 'Pipeline busy cycles divided by full wave window and pipeline count'],
    ['LDS 读写', 'LDS reads/writes'], ['其它', 'other'], ['管线数', 'pipeline count'],
    ['上被 trace 的', 'with'], ['选中的这一次', 'Selected occurrence'],
    ['它依赖于', 'Depends on'], ['依赖它的', 'Dependents'],
    ['寄存器', 'Register'], ['无', 'None'], ['去往', 'To'], ['来自', 'From'],
    ['值', 'Value'], ['差', 'Difference'],
    ['VALU（含 MFMA）', 'VALU (including MFMA)'],
    ['被 trace 的 wave 的平均指令数 × 这次 dispatch 的 wave 总数，对比 SQ 的计数', 'mean instructions per traced wave × total waves in this dispatch, compared with SQ counters'],
    ['trace：每个 wave', 'trace: per wave'], ['× wave 总数', '× total waves'],
    ['计数器的值', 'counter value'],
    ['trace 只看了目标 CU 上的 wave，计数器数的是整机所有 wave。每个 wave 执行的指令一样多时两边应该相等', 'The trace follows waves on the target CU, while counters cover every wave on the GPU. Values should agree when all waves execute the same instruction path'],
    ['：这次对上了。', ': values agree.'],
    ['；差得多说明各 wave 走的路径不一样，或者几遍运行的行为不同。', '; a larger difference suggests varying wave paths or differences between passes.'],
    ['时间', 'Time'], [' 到 ', ' to '], ['一个值', 'one value'],
    ['个 SE 的全部 CU', 'SEs, covering all their CUs'],
    ['个 workgroup 的', 'threadblocks had'],
    ['SQ · 每个 SIMD 的指令定序器（指令数、活跃 / 等待 cycle、LDS、MFMA）', 'SQ · per-SIMD instruction scheduler (instruction counts, active/wait cycles, LDS, MFMA)'],
    ['SQC · 指令 / 标量数据 cache', 'SQC · instruction / scalar data cache'],
    ['TCC · L2 cache（每个通道一个实例）', 'TCC · L2 cache (one instance per channel)'],
    ['TCP · 向量 L1 数据 cache', 'TCP · vector L1 data cache'],
    ['TA · 访存地址处理', 'TA · memory address processing'],
    ['TD · 访存数据返回', 'TD · memory data return'],
    ['TCA · L2 仲裁', 'TCA · L2 arbitration'],
    ['SPI · workgroup 管理（发射 wave、资源分配）', 'SPI · threadblock scheduling (wave launch and resource allocation)'],
    ['GRBM · 全局忙闲', 'GRBM · global activity'],
    ['CPC · 命令处理器（compute）', 'CPC · compute command processor'],
    ['CPF · 命令处理器（fetcher）', 'CPF · fetch command processor'],
    ['kernel 性能报告', 'kernel performance report'],
    ['语言', 'Language'], ['中文', 'Chinese'],
    ['视图', 'View'], ['展开 wave 槽', 'Expand wave slots'], ['合并 wave 槽', 'Collapse wave slots'],
    ['wave 标签', 'Wave labels'], ['状态条', 'State bars'], ['显示 stall', 'Show stall'],
    ['指令文字', 'Instruction text'], ['源码', 'Source'], ['依赖线', 'Dependencies'],
    ['计数器等待', 'Counter wait'], ['寄存器(视窗内)', 'Registers (in view)'],
    ['cycle 范围', 'Cycle range'], ['应用', 'Apply'], ['全程', 'Full run'],
    ['绝对时钟', 'Absolute clock'], ['汇编', 'Assembly'], ['函数', 'Function'],
    ['只看本次执行过的', 'Executed only'], ['◀ 上一次', '◀ Previous'], ['下一次 ▶', 'Next ▶'],
    ['地址', 'Address'], ['指令详情', 'Instruction details'], ['第几条', 'Listing position'],
    ['次数', 'Hits'], ['源码行', 'Source line'], ['执行图', 'Execution graph'],
    ['标记', 'Marks'], ['热点', 'Hotspots'], ['统计', 'Statistics'], ['性能计数器', 'Performance counters'],
    ['说明', 'Guide'], ['✕ 关闭', '✕ Close'], ['每行行号右边那个数：本视图里这一行的指令一共占了多少 cycles（k = 千，M = 百万）；鼠标放上去看执行次数', 'The number beside each line is its instruction cycles in this view (k = thousand, M = million); hover for hit count'],
    ['行号右边的数 = 这一行的 cycles', 'Number beside line = cycles on that line'],
    ['当前显示的这一次 kernel 运行；在右下“执行图”里单击节点切换', 'Current kernel launch; select another node in the execution graph'],
    ['每个 SIMD 一条合并时间线 / 展开为该 SIMD 上的每个 wave 槽', 'One merged timeline per SIMD / expand into its wave slots'],
    ['在每个 wave 的时间段开头标出它是哪个软件 wave：tg#B·waveW（tg = threadgroup，即 workgroup；B = 这个 CU 上第 B 个启动的 threadgroup，不是 grid 里的 blockIdx；W = 该 threadgroup 内的 wave 下标）', 'Label each wave as tg#B·waveW at its start; B is the launch order of the threadblock on this CU, W is the wave index in it. Grid blockIdx is unavailable.'],
    ['每个 wave 槽下方的状态条：EXEC / WAIT / IDLE / STALL（rocprofv3 解码的 wave 状态）', 'Decoded EXEC / WAIT / IDLE / STALL state below each wave slot'],
    ['把指令的 stall 段（已取到但还发不出去）用半透明画出来', 'Show the stalled portion of instructions with transparency'],
    ['放大后在色块内显示指令助记符', 'Show mnemonics inside blocks when zoomed in'],
    ['右侧弹出源码面板：整个文件、可上下翻，选中的指令对应的那一行实时高亮（快捷键 s）', 'Open the source panel and highlight the selected instruction line (shortcut s)'],
    ['s_waitcnt ← 它等待的访存指令（rocprofv3 解码器给出的 waitcnt 依赖）', 's_waitcnt ← memory instructions it waits for (decoder dependencies)'],
    ['s_barrier ← 同一个 workgroup 里最后到达的那个 wave（跨 wave、跨 SIMD；推断）', 's_barrier ← last arriving wave in its threadblock (inferred across SIMDs)'],
    ['寄存器 写→读。关闭时只对选中的指令画', 'Register write → read; when off, show only the selected instruction'],
    ['坐标轴和各处的时刻用 ns 显示（cycle ÷ 这次 trace 实测的 shader clock 频率）', 'Show time in ns using the shader clock measured in this trace'],
    ['坐标轴显示这个 SE 的原始 shader clock，而不是相对 trace 起点', 'Show the raw shader clock for this SE'],
    ['过滤：助记符 / 寄存器 / 源码行…', 'Filter: mnemonic / register / source line…'],
    ['该指令上一次出现 (p)', 'Previous occurrence (p)'], ['该指令下一次出现 (n)', 'Next occurrence (n)'],
    ['这条指令是汇编里（同一个函数，从上到下）第几条同名指令 / 共几条', 'Position among instructions with the same mnemonic in this function'],
    ['Hit：执行次数', 'Hit: execution count'], ['Latency：stall + 发射，按 rocprofv3 的口径', 'Latency: stall + issue (rocprofv3)'],
    ['Stall：取到了但发不出去的 cycle', 'Stall: cycles before issue'], ['Idle：上一条指令发完到这条开始之间的空档', 'Idle: gap after the previous issue'],
    ['关闭源码面板（也可以按 Esc，或再点一次工具栏的“源码”）', 'Close source panel (also Esc or the Source toolbar button)'],
    ['正在加载这个视图的数据…', 'Loading this view…'], ['加载不到', 'Cannot load'],
    ['这个视图的数据在报告旁边的目录里，要和 report.html 放在一起', 'Keep the view data directory beside report.html'],
    ['正在加载', 'Loading'], ['加载失败', 'Load failed'],
    ['时间线上显示的是哪个硬件位置上的 wave（XCC / SE / 目标 CU）。thread trace 对每个选中的 SE 逐条指令记录一个目标 CU；落点见右下“执行图”', 'Hardware location shown on the timeline (XCC / SE / target CU). One target CU is instruction traced per selected SE; see the placement map.'],
    ['rocprofv3 kernel trace 的 End − Start。前一个数是做 thread trace 的那一遍，括号里是什么都不挂、只记 dispatch 的那一遍', 'End − Start from rocprofv3 kernel trace. The first value is from the thread trace pass; the parenthesized value is from discovery.'],
    ['由这次 trace 的两个 (shader clock, 实时钟) 采样点算出；1 cycle =', 'Computed from two (shader clock, realtime) samples in this trace; 1 cycle ='],
    ['从第一个 wave 启动到最后一个 wave 结束（被 trace 的 SE 上所有 CU 的占用记录）', 'From the first wave start to the last wave end across traced SEs'],
    ['被 trace 的 wave 数 / 这次 dispatch 的 wave 总数（grid ÷ workgroup × 每个 workgroup 的 wave 数）', 'Traced waves / total waves in this dispatch'],
    ['本视图，由 trace 推算：每个 SIMD 上 MFMA 的管线 cycles（发射成功时刻起，按指令表的周期数）÷（第一条 MFMA 开始 → 最后一条结束），4 个 SIMD 取平均。一个 SIMD 的 matrix 管线一次只跑一条，上限 100%', 'Trace estimated matrix pipeline utilization: busy cycles divided by the first to last MFMA window, averaged over SIMDs. Maximum 100%.'],
    ['rocprofv3 派生指标（整机、整个 dispatch）：', 'rocprofv3 derived metric (whole GPU and dispatch):'],
    ['rocprofv3 派生指标 OccupancyPercent：wave 槽占用占上限的百分比（整机、整个 dispatch）', 'rocprofv3 OccupancyPercent: occupied wave slots as a percentage of capacity, whole GPU and dispatch'],
    ['dispatch 用时', 'Dispatch duration'], ['不挂采集', 'without profiling'], ['wave 活动', 'Wave activity'], ['MFMA 管线占用', 'MFMA pipeline utilization'],
    ['单击：显示/隐藏；双击：只看这一类', 'Click to show/hide; double click to show only this class'],
    ['实色 = 发射 / 执行　半透明 = stall / 阻塞　MFMA 的淡色尾巴 = 在 matrix 管线里执行（指令表周期数）', 'Solid = issue / execute   Translucent = stall / blocked   MFMA tail = matrix pipeline execution (instruction table)'],
    ['滚轮缩放，拖动平移，Shift+拖动框选 cycle 范围，单击色块选中指令；更多见右下“说明”', 'Wheel to zoom, drag to pan, Shift+drag to select a cycle range, click a block to select an instruction; see Guide'],
    ['这次 dispatch 没有被 trace 的 wave：目标 CU 上没有它的 workgroup', 'No waves of this dispatch were traced: no threadblock ran on the target CU'],
    ['它的 wave 在哪些 CU 上，见右下“执行图”里的落点图；换 --cu / --se 再跑一次。', 'See the placement map for where its waves ran; rerun with --cu / --se.'],
    ['这个 CU 上全程为 0（trace 里没有它的采样）', 'Zero throughout on this CU (no samples in trace)'],
    ['合并（所有 wave）', 'Merge (all waves)'], ['合并', 'Merge'], ['个 wave', ' waves'], ['wave 槽', 'wave slot'],
    ['先后', 'in sequence'], ['一个点', 'one point'], ['另一遍', 'another pass'],
    ['时间 (trace 起点=0)', 'Time (trace start = 0)'], ['cycle (trace 起点=0)', 'cycle (trace start = 0)'],
    ['视窗', 'Window'], ['光标', 'Cursor'], ['阻塞', 'blocked'], ['槽', 'slot'],
    ['本槽第', 'slot occurrence #'], ['本 CU 第', 'on this CU, threadblock #'], ['个启动的 threadgroup', ' launched'],
    ['标记的名字', 'Mark name'], ['范围无效：结束必须大于开始', 'Invalid range: end must be greater than start'],
    ['这次 trace 没有时钟采样点，换算不了 ns', 'This trace has no clock samples, so ns cannot be computed'],
    ['这条指令在本视图里没有执行（被 trace 的 wave 里没有它）', 'This instruction did not execute in this view'],
    ['报告里没有这个文件的内容', 'This report has no content for this file'], ['没有源码', 'no source'],
    ['在时间线上单击一个色块，或在左侧汇编里单击一行，查看这条指令。', 'Click a timeline block or an assembly row to inspect an instruction.'],
    ['第几次 launch', 'Launch number'], ['次 launch', ' launch'], 
    ['从 1 数', 'counting from 1'], ['这条命令共 launch 它', 'This command launched it'], ['trace 了', 'traced'],
    ['用时', 'Duration'], ['trace 那一遍', 'trace pass'], ['规模', 'Launch size'],
    ['被 trace 的 wave', 'Traced waves'], ['没有（目标 CU 上没有它的 workgroup）', 'none (no threadblock on target CU)'],
    ['所有 SE', 'All SEs'], ['目标 CU', 'Target CU'], ['SIMD 掩码', 'SIMD mask'], ['计数器流', 'counter stream'],
    ['未采集', 'not collected'], ['硬件', 'Hardware'], ['这个 SE 上没有启用这个 CU 位置', 'This CU position is inactive on this SE'],
    ['它启用的是 CU', 'Active CUs:'], ['这次 dispatch', 'This dispatch'], ['这个 SE 没有被 trace，不知道它上面的 wave', 'This SE was not traced; its waves are unknown'],
    ['这块 GPU 上还没 trace 过这些 SE，先用 CU 1（rocprofv3 的默认值）', 'No prior trace is available for these SEs on this GPU; using the rocprofv3 default, CU 1'],
    ['没有 wave 在这里', 'No waves ran here'], ['时间线上显示的就是这里', 'Currently shown on the timeline'],
    ['单击：时间线切换到这个 SE 的目标 CU', 'Click to show this SE’s target CU'],
    ['没有逐条指令的 trace', 'No instruction trace'], ['每个 SE 只 trace 一个目标 CU', 'one target CU per SE'],
    ['要看它', 'To see it'], ['再跑一次', 'rerun'], ['当前', 'Current'],
    ['这次 dispatch 的 wave 落在哪', 'Where this dispatch’s waves ran'],
    ['每个节点是一次被 trace 的 kernel launch', 'Each node is a traced kernel launch'],
    ['节点里是第几次，下面是用时', 'launch number inside, duration below'],
    ['箭头是执行顺序', 'Arrows show execution order'], ['鼠标放上去看详情，单击切换到那一次', 'Hover for details; click to select'],
    ['这条命令还发起了', 'The command also launched'], ['种框架自己的 kernel', 'framework kernels'], ['没有 trace', 'not traced'],
    ['占用记录覆盖被 trace 的 SE 的每个 CU；逐条指令的 trace 只有每个 SE 的目标 CU。', 'Occupancy covers every CU of traced SEs; instruction trace covers one target CU per SE.'],
    ['trace 配置', 'Trace configuration'], ['最早', 'earliest'], ['最晚', 'latest'], ['启动', 'start'], ['结束', 'end'],
    ['持续', 'Duration'], ['类别', 'Class'], ['位置', 'Location'], ['时刻', 'Time'], ['窗口', 'Window'],
    ['来源', 'Source'], ['含义', 'Meaning'], ['尝试发射', 'Attempted issue'],
    ['管线内执行', 'Pipeline execution'], ['发射', 'Issue'], ['依赖于', 'depends on'], ['条依赖', ' dependencies'],
    ['跳转', 'taken'], ['不跳', 'not taken'], ['未运行', 'not running'],
    ['类型', 'Type'], ['代码行标记：wave 第一次执行到这一行', 'Code line mark: first execution in each wave'],
    ['这次 dispatch 的边界（占用记录）', 'Dispatch boundary (occupancy records)'],
    ['本视图', 'This view'], ['汇编里', 'In assembly'], ['文本完全相同的', 'with identical text'],
    ['全程概览 · 滑动框', 'Full run overview · brush'], ['视窗内有', 'There are'], ['多条依赖线', 'dependency lines'],
    ['放大后显示', 'zoom in to show'], ['选中 / 悬停的指令始终显示', 'selected / hovered instructions stay visible'],
    ['视窗内指令太多，寄存器依赖线放大后显示', 'Too many instructions in view; zoom in for register dependencies'],
    ['时间基准', 'Time origin'], ['都在同一条轴上，可以是负数', 'on the same axis, possibly negative'],
    ['事件', 'Event'], ['怎么来的', 'How determined'], ['第一个 wave 启动', 'First wave starts'],
    ['最后一个 wave 结束', 'Last wave ends'], ['host 发射 kernel', 'Host launches kernel'],
    ['host 认为 kernel 结束', 'Host records kernel end'], ['wave 0 的第 0 条指令', 'First instruction of wave 0'],
    ['占用记录里最早的 wave start（被 trace 的 SE 的所有 CU）', 'Earliest wave start in occupancy records of traced SEs'],
    ['占用记录里最晚的 wave end', 'Latest wave end in occupancy records'],
    ['同上，区间的宽度一样', 'Same interval width as above'],
    ['只能给区间', 'Only an interval can be determined'], ['这一段的长度是确定的', 'The duration is known'],
    ['而它必须把所有 wave 包住，于是发射时刻卡在这个区间里', 'It must contain all waves, constraining launch time to this interval'],
    ['也是 trace 里最早的可观测时刻', 'also the earliest observable time in the trace'],
    ['原始 shader clock', 'raw shader clock'], ['勾“绝对时钟”就按原值显示', 'select Absolute clock to show this value'],
    ['这次没还原出软件下标，取的是最早启动的 wave', 'Software index unavailable; using the earliest wave'],
    ['workgroup 的下标是按启动顺序编的，不是 grid 里的 blockIdx —— 那个 trace 里拿不到', 'Threadblock indices follow launch order on this CU; grid blockIdx is unavailable'],
    ['它所在的 wave 在', 'Its wave started at'], ['后发出第一条指令', 'later issued its first instruction'],
    ['后才真的执行', 'later before executing'],
    ['按指令类别分别累加（各类占不同资源，会重叠）', 'Sum each instruction class separately (resources overlap)'],
    ['按图例优先级归一（每个 cycle 只算一次）', 'Assign each cycle by legend priority (count once)'],
    ['整次 dispatch', 'Entire dispatch'], ['当前视窗', 'Current window'], ['范围', 'Range'], ['口径', 'Method'],
    ['每个 SIMD 的占用 cycles', 'Occupied cycles per SIMD'], ['按指令类别；同一 SIMD 上各 wave 相加', 'by instruction class, summed over waves on each SIMD'],
    ['构成', 'Breakdown'], ['合计', 'Total'], ['没有指令占用', 'No instruction active'], ['占满程度', 'Coverage'],
    ['matrix 管线占用', 'Matrix pipeline utilization'], ['stall 合计', 'Total stall'], ['平均 wave 数', 'Average waves'],
    ['类别 × SIMD', 'Class × SIMD'], ['归一后 cycles / 未归一 cycles / 指令数', 'attributed cycles / raw cycles / instruction count'],
    ['占用 cycles / stall cycles / 指令数', 'occupied cycles / stall cycles / instruction count'],
    ['wave 状态 cycles', 'Wave state cycles'], ['该 SIMD 上各 wave 相加', 'summed over waves on this SIMD'],
    ['每个 cycle 恰好算一次', 'each cycle counted exactly once'], ['自检没过', 'self check failed'], ['自检', 'Self check'],
    ['各类之和 + 没有指令占用 == 范围长度', 'class sum + idle == range length'],
    ['按 cycle 加权', 'weighted by cycles'], ['按指令表', 'from instruction table'],
    ['被 trace 的 CU', 'Traced CU'], ['每个 CU', 'Per CU'], ['每个 SIMD', 'Per SIMD'],
    ['第一条', 'first'], ['最后一条', 'last'], ['利用率', 'utilization'],
    ['排序', 'Sort'], ['CU 编号', 'CU ID'], ['wave 数', 'Wave count'], ['评价', 'Assessment'],
    ['两边一致', 'values agree'], ['指令周期表在这台机器上是对的', 'the instruction timing table agrees with this GPU'],
    ['最高', 'highest'], ['最低', 'lowest'], ['相差', 'difference'], ['没有明显掉队的 CU', 'No CU falls significantly behind'],
    ['基础计数器', 'Base counters'], ['rocprofv3 的派生指标', 'rocprofv3 derived metrics'],
    ['rocprofv3 算的', 'computed by rocprofv3'], ['指标', 'Metric'], ['计数器', 'Counter'],
    ['计数器时间序列', 'Counter time series'], ['实例', 'Instances'], ['每 wave', 'per wave'],
    ['只看非零', 'Nonzero only'], ['清空轨道', 'Clear tracks'], ['无匹配', 'No matches'],
    ['过滤计数器名 / 说明，例如 MFMA、LDS、TCC_HIT、stall', 'Filter counter name / description, e.g. MFMA, LDS, TCC_HIT, stall'],
    ['过滤计数器名，例如 MFMA / LDS / WAIT', 'Filter counter name, e.g. MFMA / LDS / WAIT'],
    ['这次运行没有采硬件计数器（--pmc none / --quick）。去掉 --quick 重跑就有：每个 pass 把命令完整跑一遍。', 'No hardware counters were collected (--pmc none / --quick). Rerun without --quick to collect them.'],
    ['这次 trace 没有带计数器流（--stream none）。', 'No counter stream in this trace (--stream none).'],
    ['整机、这一次 dispatch 的值，由 rocprofv3 --pmc 分', 'Whole GPU values for this dispatch, collected by rocprofv3 --pmc in'],
    ['个 pass（每个 pass 把命令重跑一遍）采到。', 'passes (the command is rerun for each pass).'],
    ['指令数这类量各遍都一样；cycle 类的量各遍略有出入。', 'Instruction counts should match across passes; cycle counts can vary.'],
    ['个；鼠标放在名字上看公式', 'metrics; hover over a name for its formula'],
    ['个；值 = 所有硬件实例之和；“每 wave” = 值 ÷', 'counters; value = sum over hardware instances; “per wave” = value ÷'],
    ['单击一行展开说明', 'click a row for details'], ['个非零', 'nonzero'], ['全程为 0：没有采样', 'zero throughout: no samples'],
    ['这个计数器有几个硬件实例（每个 XCC / SE / L2 通道…一个），和各实例的值', 'Number and values of hardware instances (XCC / SE / L2 channels…)'],
    ['勾选后作为轨道画在时间线底部，和 SIMD 时间线共用 cycle 轴。', 'Select a counter to draw a track below the timeline on the same cycle axis.'],
    ['那个 CU 的 4 个 SIMD 在一个采样周期里的计数。', 'Counts for the CU’s four SIMDs in one sample period.'],
    ['第一组和时间线是同一遍 trace；其余的是另外几遍 trace 采的，按第一个 wave 启动对齐。', 'The first group shares the timeline trace; later groups come from other trace passes aligned to the first wave.'],
    ['thread trace 自带的计数器流', 'counter stream in the thread trace'],
    ['这份报告', 'This report'], ['生成报告时做的核对', 'Checks performed while generating this report'],
    ['生成时间', 'Generated'], ['命令', 'Command'], ['工作目录', 'Working directory'],
    ['环境脚本', 'Setup script'], ['没有：用的是调用者的环境', 'none: using the caller environment'],
    ['kernel 筛选', 'Kernel filter'], ['launch 范围', 'Launch range'], ['每次 launch 重复', 'Repeats per launch'],
    ['硬件层级', 'Hardware hierarchy'], ['公式配置', 'Formula profile'], ['trace 解码器', 'Trace decoder'], ['运行目录', 'Run directory'],
    ['各 pass 耗时', 'Time per pass'], ['总耗时', 'Total runtime'],
    ['命令的输出（做 thread trace 的那一遍，最后几行）', 'Command output (last lines of the thread trace pass)'],
    ['哪些是 rocprofv3 的，哪些是这里加的', 'What rocprofv3 measured and what kperf derived'],
    ['这里加的', 'Derived by kperf'], ['怎么读', 'How to read this report'], ['操作', 'Controls'],
    ['GFX9 / CDNA 的 thread trace 记录的是“发射”', 'GFX9 / CDNA thread traces record issue'],
    ['合并时间线', 'merged timeline'], ['硬件 wave 槽', 'hardware wave slot'], ['wave 的身份', 'Wave identity'],
    ['grid 里的 block 号给不了', 'Grid block ID is unavailable'], ['时间轴', 'Timeline'], ['trace 的位置', 'Trace location'],
    ['滚轮', 'Wheel'], ['拖动', 'Drag'], ['单击色块', 'Click a block'], ['双击色块', 'Double click a block'],
    ['单击汇编行', 'Click an assembly row'], ['源码面板', 'Source panel'],
    ['上一个视图', 'Previous view'], ['取消选中', 'Clear selection'], ['平移', 'Pan'], ['缩放', 'Zoom'],
    ['全部函数', 'All functions'], ['这次运行没有被 trace 的 dispatch。', 'No dispatch was traced in this run.'],
    ['警告', 'Warning'], ['备注', 'Notes'], 
  ];
  const words = new Map(pairs);
  const pattern = new RegExp([...words.keys()].sort((a, b) => b.length - a.length)
    .map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g');
  const han = /[\u3400-\u9fff]/;
  const chineseMessages = new Map([
    ['A KTRACE event is linked to an ATT wave only when its hardware slot and time match uniquely.',
      '只有硬件 slot 和时间能唯一匹配 ATT wave 时，才会将 KTRACE 事件关联到该 wave。'],
    ['KTRACE timestamps are mapped to the ATT pass clock.', 'KTRACE 时间戳已换算到本次 ATT 的 cycle 轴。'],
  ]);
  function t(value) {
    const s = String(value);
    if (lang === 'zh') return chineseMessages.get(s) || s;
    if (!han.test(s)) return s;
    return s.replace(pattern, m => words.get(m))
      .replace(/(\d[\d,]*) 个/g, '$1')
      .replace(/(\d[\d,]*) 行/g, '$1 lines')
      .replace(/(\d+)–(\d+) 次/g, '$1–$2 launches')
      .replace(/第\s*(\d+)\s*\/\s*(\d+)\s*条/g, '#$1 of $2')
      .replace(/第\s*(\d+)\s*(?:次\s*)?launch/g, 'launch #$1')
      .replace(/第\s*(\d+)\s*次/g, 'launch #$1')
      .replace(/(\d[\d,]*) 次/g, '$1 times')
      .replace(/^到$/, 'To')
      .replace(/（/g, ' (').replace(/）/g, ')')
      .replace(/：/g, ': ').replace(/；/g, '; ').replace(/，/g, ', ')
      .replace(/。/g, '. ').replace(/、/g, ', ');
  }
  function skip(el) { return el && el.closest && el.closest('script,style,#srccode,.srcbox,.isa,[data-i18n-skip]'); }
  function translateNode(root) {
    if (!root) return;
    if (root.nodeType === Node.TEXT_NODE) {
      const parent = root.parentElement;
      if (parent && !skip(parent) && !parent.closest('#asmrows')) {
        const next = t(root.nodeValue); if (next !== root.nodeValue) root.nodeValue = next;
      }
      return;
    }
    if (root.nodeType !== Node.ELEMENT_NODE || skip(root)) return;
    for (const attr of ['title', 'placeholder', 'aria-label']) {
      if (root.hasAttribute(attr)) { const old = root.getAttribute(attr), next = t(old); if (next !== old) root.setAttribute(attr, next); }
    }
    for (const child of root.childNodes) translateNode(child);
  }
  const guideSections = {
    '哪些是 rocprofv3 的，哪些是这里加的': `<p><b>rocprofv3</b> supplies instruction times, latency and stall; wave lifetime and states; per-line hit, cycle, stall, and idle totals; counter values and derived metrics; dispatch duration; and clock samples. Its decoder also supplies the memory instructions associated with each s_waitcnt.</p>
      <p><b>kperf derives</b> instruction classes from mnemonics, MFMA pipeline windows from the architecture instruction table, barrier edges within each threadblock, register write → read edges from disassembly, and trace versus counter comparisons. Matrix timing is checked against the observed issue spacing.</p>`,
    '怎么读': `<ul>
      <li><b>Instruction issue:</b> GFX9 / CDNA thread traces record when a wave attempts to issue, how long it stalls, and when issue ends. Execution in an ALU after issue is not directly traced.</li>
      <li><b>Timeline:</b> each SIMD has a merged row. At each cycle it shows the highest priority instruction class among its waves. Expanded rows show hardware wave slots; consecutive waves in one slot share a row.</li>
      <li><b>Wave labels:</b> <code>tg#B·waveW</code> identifies threadblock launch order B on the CU and software wave index W within that threadblock. The trace does not contain grid blockIdx.</li>
      <li><b>Blocks:</b> solid color shows issue, translucent color shows stall. MFMA has a lighter tail for estimated matrix pipeline execution; later instructions can overlap that tail.</li>
      <li><b>State bars and dependencies:</b> the thin row below a wave slot shows decoded EXEC, WAIT, IDLE, and STALL states. Dependency colors distinguish counter waits, barriers, and register flow.</li>
      <li><b>Source:</b> open the source panel with <kbd>s</kbd> or click a source cell in the assembly listing. The selected instruction's line is highlighted. The adjacent number is the total cycles attributed to that source line in this view.</li>
      <li><b>Wave identity:</b> the Statistics tab lists each traced wave's SIMD, hardware slot, threadblock order, and software index. Scheduling after the first round depends on available CUs, so grid block IDs cannot be reconstructed.</li>
      <li><b>Time origin:</b> zero is the first shader clock sample in the trace. Dashed lines show first wave start and last wave end. The ns option uses the measured shader clock frequency.</li>
      <li><b>Coverage:</b> one target CU has instruction trace per selected SE. Other CUs of those SEs have occupancy records. Hardware counters cover the whole GPU and may come from separate command passes.</li>
      </ul>`,
    '操作': `<p><kbd>Wheel</kbd> zoom at the pointer; <kbd>Shift</kbd>+wheel pans horizontally; <kbd>Alt</kbd>+wheel scrolls vertically. Drag to pan and <kbd>Shift</kbd>+drag to zoom to a cycle range.</p>
      <p>Drag the overview brush to pan, drag its edges to resize, or click it to jump. Click a timeline block to select an instruction and sync the assembly listing; double click to zoom to it. Click an assembly row to find that instruction. Use <kbd>n</kbd>/<kbd>p</kbd> for the next/previous occurrence.</p>
      <p><kbd>s</kbd> toggles the source panel. <kbd>+</kbd>/<kbd>-</kbd> zoom, arrow keys pan, <kbd>0</kbd> shows the full run, <kbd>Backspace</kbd> returns to the previous view, and <kbd>Esc</kbd> clears selection.</p>`,
  };
  function translateGuide() {
    const tab = document.getElementById('tab-info');
    if (!tab) return;
    for (const heading of tab.querySelectorAll('h3')) {
      const original = Object.keys(guideSections).find(key => heading.textContent === key || heading.textContent === t(key));
      const body = heading.nextElementSibling;
      if (original && body && !body.dataset.i18nGuide) {
        body.dataset.i18nGuide = 'en';
        body.innerHTML = guideSections[original];
      }
    }
  }
  function init() {
    document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
    const sel = document.getElementById('reportLang');
    sel.value = lang;
    sel.addEventListener('change', () => {
      const url = new URL(location.href);
      try { localStorage.setItem(languageKey, sel.value); } catch (_) {}
      url.searchParams.set('lang', sel.value);
      location.assign(url.href);
    });
    if (lang === 'en') {
      CanvasRenderingContext2D.prototype.fillText = function(value, ...args) { return originalFillText.call(this, t(value), ...args); };
    }
    translateNode(document.body);
    new MutationObserver(records => {
      for (const record of records) {
        if (record.type === 'attributes') translateNode(record.target);
        else if (record.type === 'characterData') translateNode(record.target);
        else for (const node of record.addedNodes) translateNode(node);
      }
      if (lang === 'en') translateGuide();
    }).observe(document.body, {childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['title', 'placeholder', 'aria-label']});
  }
  init();
  function fillDataText(ctx, value, ...args) { return originalFillText.call(ctx, value, ...args); }
  return {lang, t, translateNode, fillDataText};
})();
