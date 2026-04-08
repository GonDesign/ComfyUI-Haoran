import { app } from "../../../scripts/app.js";

app.registerExtension({
  name: "Haoran.VideoPreview",

  async beforeRegisterNodeDef(nodeType, nodeData, _app) {
    if (nodeData.name !== "HaoranVideoPreview") return;

    const origOnExecuted = nodeType.prototype.onExecuted;

    nodeType.prototype.onExecuted = function (message) {
      origOnExecuted?.apply(this, arguments);
      if (!message?.videos?.length) return;

      const v = message.videos[0];
      const params = new URLSearchParams();
      params.set("filename", v.filename);
      params.set("subfolder", v.subfolder || "");
      params.set("type", v.type || "output");
      const videoUrl = "/view?" + params.toString();

      /* --- 已有 widget → 只更新 src --- */
      let widget = this.widgets?.find((w) => w.name === "haoran_vp");
      if (widget) {
        const vid = widget.element.querySelector("video");
        if (vid) {
          vid.src = videoUrl;
          vid.load();
        }
        return;
      }

      /* --- 首次：创建 DOM --- */
      const wrap = document.createElement("div");
      wrap.style.cssText = "width:100%;display:flex;flex-direction:column;";

      // video
      const vid = document.createElement("video");
      vid.controls = true;
      vid.preload = "metadata";
      vid.src = videoUrl;
      vid.style.cssText =
        "width:100%;display:block;" +
        "background:repeating-conic-gradient(#808080 0% 25%,#c0c0c0 0% 50%) 50%/16px 16px;" +
        "border-radius:6px 6px 0 0;outline:none;";
      wrap.appendChild(vid);

      // speed bar
      const bar = document.createElement("div");
      bar.style.cssText =
        "display:flex;align-items:center;justify-content:center;" +
        "gap:6px;padding:6px 4px;background:#1a1a2e;" +
        "border-radius:0 0 6px 6px;";

      const label = document.createElement("span");
      label.textContent = "\u500d\u901f";
      label.style.cssText = "color:#888;font-size:11px;margin-right:4px;";
      bar.appendChild(label);

      const speeds = [0.5, 0.75, 1, 1.25, 1.5, 2];
      speeds.forEach((rate) => {
        const btn = document.createElement("button");
        btn.textContent = rate + "x";
        const active = rate === 1;
        Object.assign(btn.style, {
          padding: "3px 8px",
          border: "1px solid #444",
          borderRadius: "4px",
          cursor: "pointer",
          fontSize: "11px",
          fontFamily: "inherit",
          background: active ? "#5a5a8a" : "#2a2a3e",
          color: active ? "#fff" : "#aaa",
          transition: "background .15s, color .15s",
        });
        btn.onmouseenter = () => {
          if (vid.playbackRate !== rate) btn.style.background = "#3a3a5e";
        };
        btn.onmouseleave = () => {
          if (vid.playbackRate !== rate) btn.style.background = "#2a2a3e";
        };
        btn.onclick = () => {
          vid.playbackRate = rate;
          bar.querySelectorAll("button").forEach((b) => {
            b.style.background = "#2a2a3e";
            b.style.color = "#aaa";
          });
          btn.style.background = "#5a5a8a";
          btn.style.color = "#fff";
        };
        bar.appendChild(btn);
      });
      wrap.appendChild(bar);

      /* --- 注册为 DOM Widget --- */
      widget = this.addDOMWidget("haoran_vp", "custom", wrap, {
        serialize: false,
      });

      /* 视频元数据加载后自适应节点尺寸 */
      vid.addEventListener("loadedmetadata", () => {
        const aspect = vid.videoWidth / (vid.videoHeight || 1);
        const nodeW = Math.max(this.size[0], 320);
        const vidH = nodeW / aspect;
        const barH = 36;
        const extraH = 80; // title + input ports
        this.setSize([nodeW, vidH + barH + extraH]);
      });
    };
  },
});
