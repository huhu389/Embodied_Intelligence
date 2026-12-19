import assert from 'node:assert/strict';
import test from 'node:test';
import { sendCommand } from '../static/dual/api.js';

test('推进请求断线后读取当前状态，不重复执行动作', async () => {
  const calls = [];
  const send = async (_, options) => {
    calls.push(JSON.parse(options.body).op);
    if (calls.length === 1) throw new TypeError('connection reset');
    return Response.json({ token: 'a', steps: 3, samples: [1, 2, 3] });
  };
  const frame = await sendCommand('tick', 'a', {}, send);
  assert.deepEqual(calls, ['tick', 'state']);
  assert.deepEqual(frame, { token: 'a', steps: 3 });
});

test('新场景不继承旧循环', async () => {
  const send = async (_, options) => {
    if (JSON.parse(options.body).op === 'tick') throw new TypeError();
    return Response.json({ token: 'b' });
  };
  await assert.rejects(sendCommand('tick', 'a', {}, send), /场景已切换/);
});

test('保留后端参数错误，不重试', async () => {
  const send = async () => Response.json({ error: '参数错误' }, { status: 400 });
  await assert.rejects(sendCommand('tick', 'a', {}, send), /参数错误/);
});
