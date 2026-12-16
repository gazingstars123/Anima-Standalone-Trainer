// Read the training tqdm meter only. Validation and sampling have separate totals.
function trainingMeter() {
    let tail = '', last = -1, total = 0, rates = [];
    return chunk => {
        const input = tail + chunk;
        const lines = input.split(/[\r\n]/);
        tail = lines.at(-1).slice(-1024);
        let result;
        for (const raw of lines) {
            const line = raw.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '').trim();
            const match = /^steps:\s*\d+%\|[^|]*\|\s*(\d+)\/(\d+)\s*\[([^\]]*)\]/.exec(line);
            if (!match) continue;
            const done = Number(match[1]), target = Number(match[2]);
            if (!target || done > target || (total === target && done <= last)) continue;
            if (total !== target) rates = [];
            total = target;
            last = done;
            const rate = /,\s*([\d.]+)\s*(it\/s|s\/it)/.exec(match[3]);
            if (rate && Number(rate[1]) > 0) {
                rates.push(rate[2] === 'it/s' ? 1 / Number(rate[1]) : Number(rate[1]));
                if (rates.length > 7) rates.shift();
            }
            const sorted = [...rates].sort((a,b) => a-b);
            const seconds = sorted.length >= 3 ? sorted[Math.floor(sorted.length / 2)] : null;
            result = { done, total, seconds };
        }
        return result;
    };
}

function createTrainingProgress() {
    const panel = document.createElement('div');
    panel.style.cssText = 'padding:8px 20px;font-size:.9rem;font-weight:600;flex:none;border-bottom:1px solid var(--border)';
    panel.hidden = true;
    const label = document.createElement('div');
    const bar = document.createElement('progress');
    bar.setAttribute('aria-label', 'Training steps');
    bar.style.cssText = 'width:100%;height:10px;display:block;margin-top:5px;accent-color:var(--accent)';
    panel.append(label, bar);
    document.querySelector('#job-editor .editor-header').after(panel);
    let read = trainingMeter();
    let running = false;
    return {
        setRunning(value) {
            if (value === running) return;
            running = value;
            read = trainingMeter();
            panel.hidden = !running;
            bar.removeAttribute('value');
            label.textContent = 'Waiting for training steps…';
        },
        log(chunk) {
            if (!running) return;
            const step = read(chunk);
            if (!step) return;
            const { done, total, seconds } = step;
            bar.max = total;
            bar.value = done;
            let info = 'Training · ' + done + ' / ' + total + ' · ' + Math.floor(done * 100 / total) + '%';
            if (done === total) info += ' · Steps complete';
            else if (!seconds) info += ' · Measuring speed…';
            else {
                const remaining = Math.ceil((total - done) * seconds);
                const finish = new Date(Date.now() + remaining * 1000);
                const duration = remaining < 60 ? remaining + ' s' :
                    remaining < 3600 ? Math.floor(remaining / 60) + ' min ' + remaining % 60 + ' s' :
                    Math.floor(remaining / 3600) + ' h ' + Math.floor(remaining / 60) % 60 + ' min';
                info += ' · ' + seconds.toFixed(2) + ' s/step · ~' + duration + ' left · ETA ' +
                    finish.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            }
            label.textContent = info;
        }
    };
}

if (typeof module !== 'undefined' && module.exports) module.exports = { trainingMeter };
