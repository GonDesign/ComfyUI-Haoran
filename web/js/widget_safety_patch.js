import { app } from "../../../scripts/app.js";

/**
 * Workaround for ComfyUI frontend bug: LGraphNode.updateComputedDisabled
 * crashes when the widgets array contains undefined/null entries.
 *
 * Root cause: some extensions (e.g. AlekPet extras_node.js) crash during
 * onNodeCreated, leaving undefined holes in the widgets array. The render
 * loop then dies on every frame trying to access `widget.disabled`.
 *
 * Upstream fix: https://github.com/Comfy-Org/ComfyUI_frontend/pull/5240
 * (not yet merged as of frontend 1.39.19)
 */
app.registerExtension({
  name: "Haoran.WidgetSafetyPatch",

  async setup() {
    const proto =
      typeof LGraphNode !== "undefined" ? LGraphNode.prototype : null;

    if (!proto || typeof proto.updateComputedDisabled !== "function") return;

    const origUpdate = proto.updateComputedDisabled;

    proto.updateComputedDisabled = function () {
      if (Array.isArray(this.widgets)) {
        const before = this.widgets.length;
        this.widgets = this.widgets.filter((w) => w != null);
        if (this.widgets.length < before && !this._hrWidgetPatched) {
          this._hrWidgetPatched = true;
          console.warn(
            "[Haoran] Removed",
            before - this.widgets.length,
            "undefined widget(s) from node:",
            this.title || this.type
          );
        }
      }
      return origUpdate.call(this);
    };
  },
});
