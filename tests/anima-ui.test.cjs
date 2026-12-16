// Run the UI handlers without launching Express, a browser or a trainer.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { EventEmitter } = require('node:events');
const { Writable } = require('node:stream');
const read = file => fs.readFileSync(path.join(__dirname, '../training-ui', file), 'utf8');
const server = read('server.js');
const ui = read('public/js/app.js');

function section(source, start, end) {
    const a = source.indexOf(start);
    const b = source.indexOf(end, a + start.length);
    assert.ok(a >= 0 && b > a, start);
    return source.slice(a, b);
}

test('auto-resume skips interrupted saves and rejects a wholly incomplete run', t => {
    const job = fs.mkdtempSync(path.join(__dirname, 'resume-'));
    t.after(() => fs.rmSync(job, { recursive: true, force: true }));
    const context = { fs, path, console };
    vm.runInNewContext(section(server, 'function usableState', '// Build the full TOML'), context);
    const find = () => context.findLastStateDir(job);
    assert.equal(find(), null);
    const old = path.join(job, 'output', 'old-state');
    const recent = path.join(job, 'output', 'recent-state');
    for (const dir of [old, recent]) {
        fs.mkdirSync(dir, { recursive: true });
        fs.writeFileSync(path.join(dir, 'train_state.json'), '{"current_step":12}');
    }
    assert.throws(find, /No usable state/);
    assert.equal(context.findLastStateDir(job, false), null);
    for (const name of ['model.safetensors', 'optimizer.bin', 'scheduler.bin', 'random_states_0.pkl'])
        fs.writeFileSync(path.join(old, name), 'data');
    fs.utimesSync(old, 1, 1);
    assert.equal(find(), old);
    fs.unlinkSync(path.join(old, "train_state.json"));
    assert.equal(context.usableState(old, true), true);
    assert.throws(() => context.usableState(old));
    fs.writeFileSync(path.join(old, "train_state.json"), '{"current_step":12}');
    fs.writeFileSync(path.join(recent, 'tp_state.json'), '{"parallel_size":2}');
    fs.writeFileSync(path.join(recent, '.parallel_save_id'), '2');
    fs.writeFileSync(path.join(recent, '.parallel_save_complete'), '1');
    for (const rank of ['rank_00000', 'rank_00001']) fs.mkdirSync(path.join(recent, rank));
    assert.equal(find(), old);
    fs.writeFileSync(path.join(recent, '.parallel_save_complete'), '2');
    assert.equal(find(), recent);
});

test('failed save blocks both Train and Queue', async () => {
    const calls = [];
    const context = {
        currentJob: 'example', isDirty: true, showToast() {}, gatherConfig() {return {};},
        gatherDataset: () => ({ datasets: [{ subsets: [{image_dir:'x'}, {image_dir:'X'}] }] }),
        api: url => calls.push(url), queueCall: url => calls.push(url),
        $: () => ({ value: '' }),
    };
    vm.runInNewContext(section(ui, 'function gatherNetworkArgs()', 'function gatherDataset()') +
        section(ui, 'async function saveJob()', 'function checkDirty()') +
        section(ui, 'function validNetworkSettings()', 'function renderPrompts()'), context);
    const train = section(ui, '// Auto-save first', 'if (result.error)');
    const queue = section(ui, '$("btn-queue-add").addEventListener', 'if (q) showToast');
    for (const code of [train, queue.slice(queue.indexOf('if (!currentJob)'))])
        await vm.runInNewContext('(async () => {\n' + code + '\n})()', context);
    assert.deepEqual(calls, []);
    Object.assign(context, {currentPrompts: [], serializePrompt() {}, checkDirty() {context.isDirty = false;},
        gatherDataset: () => ({datasets:[{subsets:[]}]})});
    for (const code of [train, queue.slice(queue.indexOf('if (!currentJob)'))]) {
        context.isDirty = true;
        await vm.runInNewContext('(async () => {\n' + code + '\n})()', context);
    }
    const saves = ['/api/jobs/example','/api/jobs/example/prompts'];
    assert.deepEqual(calls, [...saves, '/api/jobs/example/train/start', ...saves, '/api/queue/add']);
    calls.length = 0;
    await Promise.all([context.saveJob(), context.saveJob()]);
    assert.deepEqual(calls, [...saves, ...saves]);
    context.$ = id => ({ value: id === 'cfg-network-args' ? 'rank_dropout=1' : '' });
    assert.equal(context.validNetworkSettings(), false);
    context.$ = id => ({ value: id === 'cfg-network-args' ? 'algo=dora' : id === 'cfg-network-dropout' ? '0.2' : '' });
    assert.equal(context.validNetworkSettings(), false);
    context.$ = id => ({ value: ({'cfg-lx-algo':'dora', 'cfg-network-dropout':'0.2'})[id] || '' });
    assert.equal(context.validNetworkSettings(), false);
});

test('DDP scales the batch, TP/SP does not', () => {
    const fields = { 'ad-images':1000, 'ad-epochs':10, 'cfg-batch-size':2, 'cfg-grad-acc':2 };
    const context = { adEff: () => null, safeInt: Number,
        document: {querySelectorAll: () => [0,1]}, $: id => ({value: fields[id]}) };
    vm.runInNewContext(section(ui, 'function adRound(', 'function adApplyPreset('), context);
    fields['cfg-multigpu-mode'] = 'ddp';
    assert.equal(context.adCalc().steps, 1250);
    fields['cfg-multigpu-mode'] = 'tp_sp';
    assert.equal(context.adCalc().steps, 2500);
});

test('Stop retains ownership through close and logs the exit once', async () => {
    const proc = new EventEmitter();
    const job = { process: proc, pid: 123 };
    const runningJobs = new Map([['a', job]]);
    const exits = [];
    let stop, kills = 0, output = '';
    const logStream = new Writable({ write(chunk, enc, done) { output += chunk; done(); } });
    const ctx = { runningJobs, proc, jobName:'a', logStream, Buffer, logBuffer:[],
        MAX_LOG_LINES:100, broadcastLog() {}, broadcastStatus() {}, markQueueUserStop() {},
        app: { post(route, fn) { stop = fn; } }, sanitizeName: x => x,
        killProcess: async () => { kills++; }, onQueueJobFinished: (_, code) => exits.push(code) };
    vm.runInNewContext(section(server, "app.post('/api/jobs/:name/train/stop'", '\n});') + '\n});', ctx);
    vm.runInNewContext(section(server, 'const appendLog = (data) =>', "proc.stdout.on('data', appendLog)") +
        section(server, 'let launchError = false;', 'runningJobs.set(jobName'), ctx);
    for (let i = 0; i < 2; i++) await stop({params:{name:'a'}}, {json() {}});
    assert.equal(kills, 1);
    assert.equal(runningJobs.get('a'), job);
    proc.emit('error', new Error('test'));
    proc.emit('close', 1);
    assert.deepEqual(exits, [-1]);
    assert.equal(runningJobs.size, 0);
    assert.equal(logStream.writableEnded, true);
    assert.equal(output.match(/exit code/g).length, 1);
});

test('storage ignores stale responses and preserves literal checkpoint names', async () => {
    const fields = {}, rows = [], pending = [];
    const el = () => ({style:{}, dataset:{}, replaceChildren(){ rows.length = 0; },
        append(...nodes){ this.nodes = nodes; }, appendChild(row){ rows.push(row); }});
    const ctx = { currentJob:'first', $: id => fields[id] ??= el(),
        document:{createElement:el, createTextNode:s => s,
            querySelectorAll:() => rows.map(row => row.nodes[0]).filter(input => input.checked)},
        api:() => new Promise(resolve => pending.push(resolve)) };
    vm.runInNewContext(section(ui, 'let storageInfo =', '$("btn-storage-refresh").addEventListener'), ctx);
    const first = ctx.loadStorage();
    ctx.currentJob = 'second';
    const second = ctx.loadStorage();
    const name = 'x&amp;y.ckpt';
    pending[1]({checkpoints:[{name,step:null,bytes:12}],states:[],samples_bytes:0});
    await second;
    pending[0]({checkpoints:[],states:[],samples_bytes:0});
    await first;
    assert.equal(rows[0].nodes[0].dataset.name, name);
    assert.equal(ctx.planCleanup().delCk.length, 0);
    rows[0].nodes[0].checked = false;
    assert.equal(ctx.planCleanup().delCk[0].name, name);
    ctx.currentJob = 'third';
    assert.equal(ctx.planCleanup(), null);
});
