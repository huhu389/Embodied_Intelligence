// Never repeat a motion command after losing its response. Read the server's
// current frame once and let the normal loop decide whether to advance.
export async function sendCommand(op, token, params = {}, send = fetch) {
  const post = async (action, extra) => {
    const response = await send('/dual', {
      method: 'POST',
      headers: { 'X-Lab': '1', 'Content-Type': 'application/json' },
      body: JSON.stringify({ op: action, token, ...extra }),
    });
    const data = await response.json();
    if (!response.ok) throw Error(data.error || '仿真请求失败');
    return data;
  };

  try {
    return await post(op, params);
  } catch (error) {
    if (op !== 'tick' || !(error instanceof TypeError)) throw error;
    const state = await post('state', {});
    if (state.token !== token) throw Error('场景已切换，请刷新页面');
    // A state snapshot includes the entire trajectory. Keep only this frame.
    delete state.samples;
    return state;
  }
}
