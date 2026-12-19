import assert from 'node:assert/strict';
import test from 'node:test';
import { parseTask } from '../static/dual/intent.js';

const items = ['记号笔', '笔记本', '收纳盒', '便签'];

test('点名取物优先匹配完整物品名', () => {
  for (const text of ['拿跟笔过来', '拿根笔过来', '给我一支水笔']) {
    assert.deepEqual(parseTask(text, items), { item: '记号笔' });
  }
  assert.deepEqual(parseTask('拿笔记本', items), { item: '笔记本' });
  assert.deepEqual(parseTask('收纳盒', items), { item: '收纳盒' });
});

test('容器任务解析净重和目标', () => {
  assert.deepEqual(parseTask('我饿了，至少２３０克', items),
    { shape: 'box', objective: 'threshold', target: 230 });
  assert.equal(parseTask('我渴了，找最重的水杯', items).objective, 'max');
});

test('拒绝未知或含糊目标', () => {
  for (const text of ['手机', '笔记本电脑', '拿笔和便签', '不要拿笔']) {
    assert.throws(() => parseTask(text, items));
  }
});
