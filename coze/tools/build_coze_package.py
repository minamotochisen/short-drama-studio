# -*- coding: utf-8 -*-
"""
生成「扣子低代码工作流」的可导入 Zip 包。

只使用已有导入成功记录的三种节点：开始、大模型、结束。
格式依据见 coze/_reference/coze_workflow_dsl.md（字段、缩进、Zip 字节风格都有真实导出样本佐证）。

    python coze/tools/build_coze_package.py

产物在 coze/packages/：
    Workflow-Drama_Script_1-draft-<随机数>.zip   ← 在扣子「资源库 → 导入」里上传它
    Drama_Script_1-draft.yaml                     ← 同一份内容的明文，方便阅读
    MANIFEST.yml
"""
from __future__ import annotations

import io
import re
import struct
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COZE = HERE.parent
PROMPTS = COZE / "prompts"
PACKAGES = COZE / "packages"
ICON = "https://lf3-static.bytednsdoc.com/obj/eden-cn/dvsmryvd_avi_dvsm/ljhwZthlaukjlkulzlp/icon"
DESC = {
    "start": "工作流的起始节点，用于设定启动工作流需要的信息",
    "end": "工作流的最终节点，用于返回工作流运行后的结果信息",
    "llm": "调用大语言模型,使用变量和提示词生成回复",
}


def q(text: str) -> str:
    """YAML 双引号单行字符串：换行写成 \\n，引号和反斜杠转义。"""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "\\n") + '"'


def start_node(outputs: list[tuple[str, str, bool]]) -> str:
    lines = [
        '    - id: "100001"', "      type: start", "      title: 开始",
        f"      icon: {ICON}/icon-Start-v2.jpg", f"      description: {q(DESC['start'])}",
        "      position:", "        x: -2400", "        y: 0", "      parameters:", "        node_outputs:",
    ]
    for name, typ, required in outputs:
        lines += [f"            {name}:", f"                type: {typ}",
                  f"                required: {'true' if required else 'false'}", "                value: null"]
    return "\n".join(lines)


def end_node(inputs: list[tuple[str, str, str]]) -> str:
    lines = [
        '    - id: "900001"', "      type: end", "      title: 结束",
        f"      icon: {ICON}/icon-End-v2.jpg", f"      description: {q(DESC['end'])}",
        "      position:", "        x: 2400", "        y: 0", "      parameters:", "        node_inputs:",
    ]
    for name, typ, ref in inputs:
        node, path = ref.split(".", 1)
        lines += [f"            - name: {name}", "              input:", f"                type: {typ}",
                  "                value:", f"                    path: {path}", f'                    ref_node: "{node}"']
    lines.append("        terminatePlan: returnVariables")
    return "\n".join(lines)


def llm_node(node_id: str, title: str, x: int, inputs: list[tuple[str, str, str]], prompt: str,
             system_prompt: str, max_tokens: int = 4096) -> str:
    params = [
        ("apiMode", "integer", '"0"'), ("maxTokens", "integer", f'"{max_tokens}"'),
        ("spCurrentTime", "boolean", "false"), ("spAntiLeak", "boolean", "false"),
        ("responseFormat", "integer", '"2"'),  # 2 = JSON 输出
        ("modelName", "string", "Kimi-K2-250905"), ("modelType", "integer", '"1763350148"'),
        ("generationDiversity", "string", "balance"), ("parameters", "object", "null"),
        ("prompt", "string", q(prompt)), ("enableChatHistory", "boolean", "false"),
        ("chatHistoryRound", "integer", '"3"'), ("systemPrompt", "string", q(system_prompt)),
        ("stableSystemPrompt", "string", '""'), ("canContinue", "boolean", "false"),
        ("loopPromptVersion", "string", '""'), ("loopPromptName", "string", '""'),
        ("loopPromptId", "string", '""'),
    ]
    lines = [
        f'    - id: "{node_id}"', "      type: llm", f"      title: {title}",
        f"      icon: {ICON}/icon-LLM-v2.jpg", f"      description: {q(DESC['llm'])}", '      version: "3"',
        "      position:", f"        x: {x}", "        y: 0", "      parameters:", "        fcParamVar:",
        "            knowledgeFCParam: {}", "        llmParam:",
    ]
    for name, typ, value in params:
        lines += [f"            - name: {name}", "              input:", f"                type: {typ}",
                  f"                value: {value}"]
    lines.append("        node_inputs:")
    for name, typ, ref in inputs:
        node, path = ref.split(".", 1)
        lines += [f"            - name: {name}", "              input:", f"                type: {typ}",
                  "                value:", f"                    path: {path}", f'                    ref_node: "{node}"']
    lines += ["        node_outputs:", "            output:", "                type: string", "                value: null",
              "        settingOnError:", "            processType: 1", "            retryTimes: 0",
              "            switch: false", "            timeoutMs: 180000"]
    return "\n".join(lines)


def edge(source: str, target: str) -> str:
    return f'    - source_node: "{source}"\n      target_node: "{target}"'


# ---------------------------------------------------------------- Zip 打包

class _NoSeek(io.RawIOBase):
    """不可 seek 的写入目标：迫使 zipfile 走流式 + data descriptor（flags=0x08）。"""

    def __init__(self):
        super().__init__()
        self.buf = io.BytesIO()

    def writable(self):
        return True

    def write(self, b):
        return self.buf.write(b)


def _normalize_go_style(buf: bytearray) -> bytes:
    """把 zipfile 的产物修成 Go archive/zip 流式风格：时间戳清零、vmade=20、外部属性清零。"""
    off = 0
    while True:
        i = buf.find(b"PK\x03\x04", off)
        if i < 0:
            break
        struct.pack_into("<HH", buf, i + 10, 0, 0)
        n, m = struct.unpack_from("<HH", buf, i + 26)
        off = i + 30 + n + m
    off = 0
    while True:
        i = buf.find(b"PK\x01\x02", off)
        if i < 0:
            break
        struct.pack_into("<H", buf, i + 4, 20)
        struct.pack_into("<HH", buf, i + 12, 0, 0)
        struct.pack_into("<I", buf, i + 38, 0)
        n, m, k = struct.unpack_from("<HHH", buf, i + 28)
        off = i + 46 + n + m + k
    return bytes(buf)


def pack(name: str, workflow_id: str, yaml_body: str, desc: str, out: Path, draft: str = "0001") -> None:
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9_]*$", name):
        raise ValueError("name 必须匹配 ^[a-zA-Z][a-zA-Z0-9_]*$")
    if not (workflow_id.isdigit() and 15 <= len(workflow_id) <= 20):
        raise ValueError("workflow_id 必须是 15~20 位数字字符串")
    manifest = (
        "type: Workflow\nversion: 1.0.0\nmain:\n"
        f"    id: {workflow_id}\n    name: {name}\n    desc: {desc}\n"
        '    icon: plugin_icon/workflow.png\n    version: ""\n    flowMode: 0\n    commitId: ""\nsub: []\n'
    )
    root = f"Workflow-{name}-draft-{draft}"
    sink = _NoSeek()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED) as zf:
        for arc, text in (("MANIFEST.yml", manifest), (f"workflow/{name}-draft.yaml", yaml_body)):
            info = zipfile.ZipInfo(f"{root}/{arc}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, text)
    out.write_bytes(_normalize_go_style(bytearray(sink.buf.getvalue())))


def verify(path: Path) -> list[str]:
    """自查 Zip 的 7 项字节要求，返回不满足的项。"""
    data = path.read_bytes()
    problems = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = zf.infolist()
        if [i.filename.split("/")[1] for i in infos] != ["MANIFEST.yml", "workflow"]:
            problems.append("条目顺序或数量不对（应为 MANIFEST 在前 + 一个 workflow 文件）")
        for info in infos:
            if info.flag_bits & 0x08 != 0x08:
                problems.append(f"{info.filename}: flags 不是 0x08")
            if info.date_time != (1980, 0, 0, 0, 0, 0):  # 时间戳字段清零后 zipfile 读出来就是这个
                problems.append(f"{info.filename}: 时间戳未清零")
            if info.compress_type != zipfile.ZIP_DEFLATED:
                problems.append(f"{info.filename}: 不是 DEFLATE")
            if info.is_dir():
                problems.append(f"{info.filename}: 不应有目录条目")
            if info.external_attr != 0:
                problems.append(f"{info.filename}: 外部属性不为 0")
            if info.create_system != 0:
                problems.append(f"{info.filename}: 不是 DOS(0) 系统")
            zf.read(info)  # 读一遍，内容损坏会在这里抛异常
    return problems


# ---------------------------------------------------------------- 主流程

def build() -> int:
    import random
    p1 = (PROMPTS / "P1_剧本与文案.md").read_text(encoding="utf-8").strip()
    p2 = (PROMPTS / "P2_角色卡与场景卡.md").read_text(encoding="utf-8").strip()
    p3 = (PROMPTS / "P3_分镜表.md").read_text(encoding="utf-8").strip()

    name = "Drama_Script_1"
    workflow_id = str(random.randint(10**18, 10**19 - 1))
    desc = "短剧素材工厂 第一步：题材 → 剧本与文案 → 角色卡与场景卡 → 分镜表"
    nodes = [
        start_node([("topic", "string", True), ("num_shots", "integer", False)]),
        llm_node("200001", "剧本与文案", -1800,
                 [("topic", "string", "100001.topic"), ("num_shots", "integer", "100001.num_shots")],
                 "【题材】{{topic}}\n【本集镜头数参考】{{num_shots}}", p1),
        llm_node("300001", "角色卡与场景卡", -600,
                 [("script", "string", "200001.output")], "【剧本】\n{{script}}", p2),
        llm_node("400001", "分镜表", 600,
                 [("script", "string", "200001.output"), ("cards", "string", "300001.output"),
                  ("num_shots", "integer", "100001.num_shots")],
                 "【剧本】\n{{script}}\n\n【角色卡与场景卡】\n{{cards}}\n\n【镜头数量】{{num_shots}}", p3),
        end_node([("script", "string", "200001.output"), ("cards", "string", "300001.output"),
                  ("shots", "string", "400001.output")]),
    ]
    edges = [edge("100001", "200001"), edge("200001", "300001"), edge("300001", "400001"),
             edge("400001", "900001")]
    yaml_body = "\n".join([
        "schema_version: 1.0.0", f"name: {name}", f"id: {workflow_id}", f"description: {q(desc)}",
        "mode: workflow", "icon: plugin_icon/workflow.png", "nodes:", "\n".join(nodes), "edges:", "\n".join(edges), "",
    ])

    PACKAGES.mkdir(parents=True, exist_ok=True)
    out = PACKAGES / f"Workflow-{name}-draft-0001.zip"
    pack(name, workflow_id, yaml_body, desc, out)
    (PACKAGES / f"{name}-draft.yaml").write_text(yaml_body, encoding="utf-8")

    problems = verify(out)
    print(f"已生成 {out.name}  ({out.stat().st_size} 字节)")
    print("Zip 字节自查:", "通过" if not problems else "；".join(problems))
    try:
        import yaml  # type: ignore
        doc = yaml.safe_load(yaml_body)
        kinds = [n["type"] for n in doc["nodes"]]
        print(f"YAML 解析: 通过，{len(kinds)} 个节点 {kinds}，{len(doc['edges'])} 条连线")
    except ImportError:
        print("YAML 解析: 未安装 PyYAML，跳过（可执行 uv run --with pyyaml python 本脚本）")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(build())
