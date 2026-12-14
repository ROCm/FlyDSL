"""AMD GPU kernel performance harness: trace a kernel on the real GPU with rocprofv3
(ATT thread trace + hardware performance counters) and build a self-contained HTML timeline
report. Everything rocprofv3 measures is taken from rocprofv3 unchanged; what it does not
measure and the report adds (MFMA execution windows, barrier hand-offs, register def/use) is
marked as derived in the report."""

__version__ = "0.1.0"
