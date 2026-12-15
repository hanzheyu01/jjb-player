#!/usr/bin/env bash
# 下载 KataGo v1.18.1 Linux CPU 引擎与 b10c128 网络到 katago/ 目录。
# 未执行本脚本时，服务会自动回退到内置价值搜索，仍可正常对弈。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p katago

ENGINE_ZIP="katago-v1.18.1-eigen-linux-x64+bs50.zip"
ENGINE_URL="https://github.com/lightvector/KataGo/releases/download/v1.18.1/${ENGINE_ZIP}"
NET_URL="https://media.katagotraining.org/uploaded/networks/zips/kata1/kata1-b10c128-s1141046784-d204142634.zip"

echo "[1/3] 下载 KataGo 引擎..."
curl -sSL --max-time 300 -o "$ENGINE_ZIP" "$ENGINE_URL"
unzip -o "$ENGINE_ZIP" -d katago
chmod +x katago/katago || true

echo "[2/3] 下载 b10c128 网络..."
curl -sSL --max-time 300 -o kata-b10c128.zip "$NET_URL"
unzip -o kata-b10c128.zip -d katago
# 把模型统一命名为 server 期望的文件名
MODEL=$(unzip -Z1 kata-b10c128.zip | grep 'model.txt.gz' | head -1 || true)
if [ -n "$MODEL" ]; then
  cp "katago/$MODEL" katago/kata-b10c128.txt.gz
fi

echo "[3/3] 清理临时压缩包..."
rm -f "$ENGINE_ZIP" kata-b10c128.zip

echo "完成。katago/ 内容："
ls -lh katago/
