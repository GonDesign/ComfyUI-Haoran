import { app } from "../../../scripts/app.js";

const NODE_NAME = "HaoranFrameSequenceLoader";

app.registerExtension({
  name: "Haoran.FrameSequenceLoader",

  async beforeRegisterNodeDef(nodeType, nodeData, _app) {
    if (nodeData.name !== NODE_NAME) return;

    // ── 节点创建：添加"选择文件夹"按钮 ──
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);

      this.addWidget("button", "📁 选择文件夹", null, async () => {
        try {
          const resp = await fetch("/haoran/select_folder", {
            method: "POST",
          });
          const data = await resp.json();
          if (data.path) {
            const w = this.widgets.find((w) => w.name === "文件夹路径");
            if (w) {
              w.value = data.path;
              app.graph.setDirtyCanvas(true);
            }
          }
        } catch (e) {
          console.warn("[Haoran加载序列帧] 文件夹选择失败:", e);
        }
      });

      this._seqVideoWidget = null;
      return r;
    };

    // ── 执行完成：显示预览视频 + 帧信息 ──
    const origExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      origExecuted?.apply(this, arguments);

      const videoInfo = message?.videos?.[0];
      const frameInfo = message?.frame_info?.[0];
      if (!videoInfo && !frameInfo) return;

      // 清理旧 widget
      if (this._seqVideoWidget) {
        const idx = this.widgets.indexOf(this._seqVideoWidget);
        if (idx > -1) this.widgets.splice(idx, 1);
        this._seqVideoWidget = null;
      }

      const container = document.createElement("div");
      container.style.cssText = "width:100%;text-align:center;";

      // 视频播放器
      if (videoInfo) {
        const params = new URLSearchParams({
          filename: videoInfo.filename,
          subfolder: videoInfo.subfolder || "",
          type: videoInfo.type || "temp",
        });
        const video = document.createElement("video");
        video.src = "/view?" + params.toString();
        video.autoplay = true;
        video.loop = true;
        video.muted = true;
        video.playsInline = true;
        video.controls = true;
        video.style.cssText =
          "width:100%;display:block;border-radius:6px 6px 0 0;" +
          "background:#000;outline:none;";
        container.appendChild(video);
      }

      // 信息栏
      if (frameInfo) {
        const bar = document.createElement("div");
        bar.style.cssText =
          "font-size:11px;color:#aaa;padding:6px 4px;background:#1a1a2e;" +
          "border-radius:0 0 6px 6px;display:flex;justify-content:center;" +
          "gap:6px;flex-wrap:wrap;";
        const items = [
          frameInfo.cat_id,
          `${frameInfo.frame_count}帧`,
          frameInfo.duration,
          frameInfo.resolution,
          `${frameInfo.fps}fps`,
        ];
        bar.innerHTML = items
          .map((t) => `<span>${t}</span>`)
          .join('<span style="color:#555">·</span>');
        container.appendChild(bar);
      }

      this._seqVideoWidget = this.addDOMWidget(
        "haoran_seq_preview",
        "custom",
        container,
        { serialize: false },
      );

      // 视频元数据加载后自适应节点高度
      const vid = container.querySelector("video");
      if (vid) {
        vid.addEventListener("loadedmetadata", () => {
          const aspect = vid.videoWidth / (vid.videoHeight || 1);
          const nodeW = Math.max(this.size[0], 300);
          const vidH = nodeW / aspect;
          this.setSize([nodeW, vidH + 160]);
        });
      }
    };
  },
});
