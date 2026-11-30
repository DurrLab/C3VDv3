// Synchronized playback for groups of YouTube embeds.
//
// Markup: a button with class "sync-play" and data-group="<name>", plus the
// iframes of that group with class "sync-<name>" (their src must include
// enablejsapi=1). The button toggles play/pause for the whole group.
//
// While a group plays, it is checked every 200 ms:
//   - if any video is still loading or buffering, the others are held (paused)
//     until it catches up, then all resume from the same time;
//   - any video that drifts more than DRIFT_S seconds from the first one is re-seeked;
//   - pausing one video by hand pauses the whole group;
//   - when any video ends, the whole group stops; clicking the button again
//     replays everyone from the start.
// Videos are muted, because browsers block unmuted playback started from outside an embed.
(function () {
    var DRIFT_S = 0.15;
    var TICK_MS = 200;
    var GRACE_MS = 1500;          // ignore pauses this long after we issue play commands
    var HOLD_AFTER_TICKS = 2;     // hold the group only if a video waits this many ticks in a row
    var SEEK_COOLDOWN_MS = 1000;  // minimum time between drift corrections

    var groups = {};

    document.querySelectorAll('.sync-play').forEach(function (button) {
        var name = button.dataset.group;
        groups[name] = {
            name: name,
            button: button,
            label: button.textContent,
            players: [],
            ready: 0,
            active: false,
            holding: false,
            finished: false,
            waitTicks: 0,
            lastSeek: 0,
            graceUntil: 0,
            timer: null
        };
        button.disabled = true; // enabled once every player in the group is ready
        button.addEventListener('click', function () {
            var g = groups[name];
            if (g.active) { stop(g); } else { start(g); }
        });
    });

    window.onYouTubeIframeAPIReady = function () {
        Object.keys(groups).forEach(function (name) {
            var g = groups[name];
            document.querySelectorAll('.sync-' + name).forEach(function (iframe) {
                var player = new YT.Player(iframe, {
                    events: {
                        onReady: function () {
                            player.mute();
                            g.ready += 1;
                            if (g.ready === g.players.length) { g.button.disabled = false; }
                        }
                    }
                });
                g.players.push(player);
            });
        });
    };

    function playAll(g) {
        g.graceUntil = Date.now() + GRACE_MS;
        g.players.forEach(function (p) { p.playVideo(); });
    }

    function start(g) {
        var S = YT.PlayerState;
        var ended = g.finished || g.players.some(function (p) { return p.getPlayerState() === S.ENDED; });
        var t = ended ? 0 : g.players[0].getCurrentTime();
        g.players.forEach(function (p) { p.mute(); p.seekTo(t, true); });
        g.finished = false;
        g.active = true;
        g.holding = false;
        g.waitTicks = 0;
        g.lastSeek = Date.now();
        g.button.textContent = 'Pause';
        playAll(g);
        clearInterval(g.timer);
        g.timer = setInterval(function () { tick(g); }, TICK_MS);
    }

    function stop(g) {
        clearInterval(g.timer);
        g.active = false;
        g.holding = false;
        g.players.forEach(function (p) { p.pauseVideo(); });
        g.button.textContent = 'Resume';
    }

    function tick(g) {
        var S = YT.PlayerState;
        var states = g.players.map(function (p) { return p.getPlayerState(); });

        if (states.indexOf(S.ENDED) !== -1) {
            // As soon as one video ends, stop the whole group; the next click replays from the start.
            stop(g);
            g.finished = true;
            g.button.textContent = g.label;
            return;
        }

        var waiting = states.some(function (s) {
            return s === S.BUFFERING || s === S.UNSTARTED || s === S.CUED;
        });

        if (waiting) {
            // Keep nudging any video that has not started (it may have ignored
            // the first play command while it was still loading).
            g.players.forEach(function (p, i) {
                if (states[i] === S.UNSTARTED || states[i] === S.CUED) { p.playVideo(); }
            });
            // Ride out short buffering blips; only hold the group if the wait persists.
            g.waitTicks += 1;
            if (g.holding || g.waitTicks >= HOLD_AFTER_TICKS) {
                g.players.forEach(function (p, i) {
                    if (states[i] === S.PLAYING) { p.pauseVideo(); }
                });
                g.holding = true;
            }
            return;
        }
        g.waitTicks = 0;

        if (g.holding) {
            // Everyone has caught up: line up only the videos that are out of step, then resume.
            alignTo(g, g.players[0].getCurrentTime());
            g.holding = false;
            playAll(g);
            return;
        }

        if (states.indexOf(S.PAUSED) !== -1 && Date.now() > g.graceUntil) {
            // Someone paused a single video by hand: pause the whole group.
            stop(g);
            return;
        }

        // Correct drift, but give the last correction time to settle first.
        if (Date.now() - g.lastSeek > SEEK_COOLDOWN_MS) {
            alignTo(g, g.players[0].getCurrentTime());
        }
    }

    // Seek only the videos more than DRIFT_S away from time t; seeking costs a rebuffer.
    function alignTo(g, t) {
        g.players.forEach(function (p) {
            if (Math.abs(p.getCurrentTime() - t) > DRIFT_S) {
                p.seekTo(t, true);
                g.lastSeek = Date.now();
            }
        });
    }

    var api = document.createElement('script');
    api.src = 'https://www.youtube.com/iframe_api';
    document.head.appendChild(api);
})();
