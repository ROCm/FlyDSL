#!/usr/bin/env bash
# Start the kperf web service (does nothing if it is already running). Safe to call repeatedly.
#   start.sh          start       start.sh stop      stop        start.sh status    show status and address
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# Optional web/config.sh may set KPERF_WEB_BIND / KPERF_WEB_PORT / KPERF_WEB_AUTH (see the top of serve.py)
[ -f "$here/config.sh" ] && . "$here/config.sh"
port="${KPERF_WEB_PORT:-8308}"
bind="${KPERF_WEB_BIND:-127.0.0.1}"
pat="[k]perf-web-marker=$here/serve.py"
running() { pgrep -f "$pat" >/dev/null 2>&1; }
case "${1:-start}" in
  stop)   pkill -f "$pat" && echo "stopped" || echo "not running" ;;
  status)
    if running; then
      echo "running: $(grep 'kperf-web: http' "$here/serve.log" | tail -1 | sed 's/^[0-9-]* [0-9:]* kperf-web: //')"
      case "$bind" in
        127.0.0.1|localhost) echo "  loopback only: forward port $port to your computer (VS Code's Ports panel, or ssh -L $port:127.0.0.1:$port …), then open http://localhost:$port/" ;;
        *) for ip in $(hostname -I 2>/dev/null); do case "$ip" in *:*|172.*|192.168.*) ;; *) echo "  http://$ip:$port/" ;; esac; done
           [ -f "$here/.auth" ] && echo "  user:password  $(cat "$here/.auth")" ;;
      esac
    else echo "not running"; fi ;;
  start)
    running && exit 0
    # keep only the most recent log so it does not pile up
    [ -f "$here/serve.log" ] && [ "$(stat -c %s "$here/serve.log")" -gt 5000000 ] && mv -f "$here/serve.log" "$here/serve.log.1"
    py="$(command -v python3 || echo /usr/bin/python3)"
    # the second argument is only a marker for pgrep / pkill (serve.py ignores its arguments)
    KPERF_WEB_BIND="$bind" KPERF_WEB_PORT="$port" ${KPERF_WEB_AUTH:+KPERF_WEB_AUTH="$KPERF_WEB_AUTH"} \
      setsid nohup "$py" "$here/serve.py" "kperf-web-marker=$here/serve.py" >> "$here/serve.log" 2>&1 < /dev/null &
    ;;
  *) echo "usage: start.sh [start|stop|status]" >&2; exit 2 ;;
esac
