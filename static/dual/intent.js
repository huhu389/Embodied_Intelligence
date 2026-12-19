// Match compound nouns before their shorter parts, especially 笔记本 and 笔.
const objectNames = /笔记本电脑|笔袋|笔盒|笔筒|笔记本|记事本|记号笔|马克笔|签字笔|圆珠笔|中性笔|水笔|笔|收纳盒|胶带|便签(?:纸)?|便利贴|密封罐|橡皮(?:擦)?|样品罐/g;
const aliases = new Map([
  ['记事本', '笔记本'],
  ['便利贴', '便签'],
  ['便签纸', '便签'],
  ['橡皮擦', '橡皮'],
]);

function namedItem(text, items) {
  const names = new Set();
  const rest = text.replace(objectNames, name => {
    if (/笔记本电脑|笔袋|笔盒|笔筒/.test(name)) {
      throw Error('桌上没有' + name + '，可试试“拿支笔过来”。');
    }
    names.add(name.endsWith('笔') ? '记号笔' : aliases.get(name) ?? name);
    return '';
  });
  if (!names.size) return null;

  const conflicting = /渴|杯|水|喝|饿|食品|食物|吃|不要|别拿|不用|取消|最重|克|多重|称重|两支|两根/;
  if (names.size !== 1 || conflicting.test(rest)) {
    throw Error('请一次指定一件桌面物品，例如“拿支笔过来”。');
  }
  const [item] = names;
  if (!items.includes(item)) {
    throw Error('当前服务不支持点名取物，请重新双击启动实验室。');
  }
  return item;
}

export function parseTask(input, items) {
  const text = input.trim().normalize('NFKC');
  const item = namedItem(text, items);
  if (item) return { item };

  const box = /饿|食品|食物|盒|吃/.test(text);
  const water = /渴|杯|水|喝/.test(text);
  const invalid = /轻|不超过|最多|[.负-]\s*\d|公斤|千克|kg/i.test(text);
  if (!text || invalid || (box && water)) {
    throw Error('请指定一种容器，并用整数克表示最低净重或选择最重样本');
  }
  const mass = text.match(/(\d+)\s*(克|g|毫升|ml)/i);
  const maximum = text.includes('最重');
  if (!mass && ((!maximum && !water && !box) || /\d/.test(text))) {
    throw Error('未识别目标。试试“拿支笔过来”“找最重的水杯”或“我饿了”。');
  }
  return {
    shape: box ? 'box' : 'cup',
    objective: maximum ? 'max' : 'threshold',
    target: mass ? Number(mass[1]) : 200,
  };
}
