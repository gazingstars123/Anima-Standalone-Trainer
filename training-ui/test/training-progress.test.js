const test = require('node:test');
const assert = require('node:assert/strict');
const { trainingMeter } = require('../public/js/training-progress');
const line = (n, rate) => '\rsteps:  12%|█▏        | ' + n + '/100 [00:01<01:00, ' + rate + ', loss=0.1]';

test('handles replay, both units and isolated stalls', () => {
    const read = trainingMeter();
    assert.deepEqual(read(line(1,'2.00it/s') + line(2,'40.00s/it') + line(3,'0.50s/it')),
        {done:3, total:100, seconds:0.5});
    assert.equal(read(line(3,'9.00s/it')), undefined);
    assert.equal(read(line(1,'9.00s/it')), undefined);
});
test('ignores validation and sampling, including nested bars', () => {
    const read = trainingMeter();
    for (const name of ['epoch validation steps','validation steps','Sampling']) {
        assert.equal(read(line(4,'1.23s/it').replace('steps',name)), undefined);
    }
});
test('reassembles fragmented chunks and waits for three readings', () => {
    const read = trainingMeter();
    const text = line(12,'2.00s/it');
    assert.equal(read(text.slice(0,20)), undefined);
    assert.deepEqual(read(text.slice(20)), {done:12,total:100,seconds:null});
    assert.equal(read(line(13,'2.00s/it')).seconds, null);
    assert.equal(read(line(14,'2.00s/it')).seconds, 2);
});
