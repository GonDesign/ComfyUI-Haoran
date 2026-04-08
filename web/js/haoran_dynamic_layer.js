import { app } from "../../../scripts/app.js";

const NODE_NAME = "HaoranDynamicLayerCompositor";
const MAX_LAYERS = 10;
const MIN_VISIBLE = 2;
const WIDGET_SUFFIXES = ["_水平对齐", "_垂直对齐", "_X偏移", "_Y偏移"];

// ── widget 显隐 ──

function hideWidget(w) {
  if (!w || w._dlc_hidden) return;
  w._dlc_hidden = true;
  w._dlc_origType = w.type;
  w._dlc_origComputeSize = w.computeSize;
  w.type = "hidden";
  w.computeSize = () => [0, -4];
}

function showWidget(w) {
  if (!w || !w._dlc_hidden) return;
  w._dlc_hidden = false;
  w.type = w._dlc_origType || w.type;
  if (w._dlc_origComputeSize) {
    w.computeSize = w._dlc_origComputeSize;
  } else {
    delete w.computeSize;
  }
}

// ── 工具函数 ──

function getHighestConnectedLayer(node) {
  let highest = 0;
  for (const inp of node.inputs || []) {
    if (inp.link != null) {
      const m = inp.name?.match(/^layer_(\d+)$/);
      if (m) highest = Math.max(highest, parseInt(m[1], 10));
    }
  }
  return highest;
}

function countLayerInputs(node) {
  let n = 0;
  for (const inp of node.inputs || []) {
    if (inp.name?.match(/^layer_\d+$/)) n++;
  }
  return n;
}

function setLayerWidgets(node, layerNum, visible) {
  for (const suffix of WIDGET_SUFFIXES) {
    const w = (node.widgets || []).find((w) => w.name === `L${layerNum}${suffix}`);
    if (w) visible ? showWidget(w) : hideWidget(w);
  }
}

// ── 核心：同步输入端口和 widget 可见性 ──

function syncDynamic(node) {
  const highest = getHighestConnectedLayer(node);
  const target = Math.min(Math.max(MIN_VISIBLE, highest + 1), MAX_LAYERS);
  const current = countLayerInputs(node);

  // 增加不足的 layer 输入端口
  if (target > current) {
    for (let i = current + 1; i <= target; i++) {
      node.addInput(`layer_${i}`, "*");
    }
  }

  // 移除尾部未连线的多余端口（从大到小逐个移除）
  if (target < current) {
    for (let i = current; i > target; i--) {
      const idx = (node.inputs || []).findIndex(
        (inp) => inp.name === `layer_${i}`,
      );
      if (idx >= 0 && !node.inputs[idx].link) {
        node.removeInput(idx);
      }
    }
  }

  // 同步 widget 显隐
  for (let i = 1; i <= MAX_LAYERS; i++) {
    setLayerWidgets(node, i, i <= target);
  }

  // 刷新节点尺寸
  const sz = node.computeSize();
  node.setSize([Math.max(sz[0], node.size?.[0] || 200), sz[1]]);
  app.graph?.setDirtyCanvas?.(true, true);
}

// ── 注册扩展 ──

app.registerExtension({
  name: "Haoran.DynamicLayerCompositor",

  async beforeRegisterNodeDef(nodeType, nodeData, _app) {
    if (nodeData.name !== NODE_NAME) return;

    // ── configure（加载已保存工作流）──
    const origConfigure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (data) {
      // 先让 LiteGraph 还原所有 inputs / widgets / links
      origConfigure?.apply(this, arguments);
      // 还原后再同步动态可见性
      syncDynamic(this);
    };

    // ── 连线变更 ──
    const origConnChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (...args) {
      origConnChange?.apply(this, args);
      syncDynamic(this);
    };
  },

  // ── 新建节点 ──
  async nodeCreated(node) {
    if (node.comfyClass !== NODE_NAME) return;

    // INPUT_TYPES 声明了 10 个 layer，新建时只保留前 MIN_VISIBLE 个
    // 从尾部向头部移除，保证索引不错位
    for (let i = MAX_LAYERS; i > MIN_VISIBLE; i--) {
      const idx = (node.inputs || []).findIndex(
        (inp) => inp.name === `layer_${i}`,
      );
      if (idx >= 0) node.removeInput(idx);
    }

    // 隐藏对应 widget
    for (let i = MAX_LAYERS; i > MIN_VISIBLE; i--) {
      setLayerWidgets(node, i, false);
    }

    // 刷新尺寸
    requestAnimationFrame(() => {
      const sz = node.computeSize();
      node.setSize([Math.max(sz[0], node.size?.[0] || 200), sz[1]]);
      app.graph?.setDirtyCanvas?.(true, true);
    });
  },
});
