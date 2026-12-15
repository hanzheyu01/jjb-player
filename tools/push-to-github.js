#!/usr/bin/env node
/* ============================================================================
 * push-to-github.js —— 在 github.com 被网络阻断的环境中，通过 GitHub 官方
 *                      REST Git Data API（api.github.com）推送本地代码。
 *
 * 背景：`git push` 走的是 github.com:443，在部分网络环境下会被阻断（连不上、
 *       超时），而 api.github.com 往往仍可正常访问。本脚本走 API 完成同样的
 *       事：上传 blob → 建 tree → 建 commit → 更新分支引用。
 *
 * 用法：
 *   1) 准备一个有 repo 权限的 GitHub Personal Access Token（以 ghp_ 开头）
 *   2) 任选一种方式提供 token：
 *        · 环境变量  GITHUB_TOKEN=ghp_xxx node tools/push-to-github.js
 *        · 同目录文件  .gh-token（内容为 token 单行文本，已在 .gitignore 中）
 *   3) 在项目根目录执行：node tools/push-to-github.js
 *
 * 仓库信息自动从 `git remote get-url origin` 解析，无需手工填写。
 * ========================================================================== */

const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const API = 'https://api.github.com';

/* ---------- 1. 读取 token ---------- */
function readToken() {
  if (process.env.GITHUB_TOKEN && process.env.GITHUB_TOKEN.trim()) {
    return process.env.GITHUB_TOKEN.trim();
  }
  const candidates = [
    path.join(ROOT, '.gh-token'),
    path.join(ROOT, '..', '_tok.txt')   // 兼容 WorkBuddy 会话中暂存的位置
  ];
  for (const f of candidates) {
    try {
      const t = fs.readFileSync(f, 'utf8').trim();
      if (t) return t;
    } catch (_) { /* 继续找下一个 */ }
  }
  throw new Error(
    '未找到 GitHub Token。请设置环境变量 GITHUB_TOKEN，\n' +
    '或在项目根目录放置 .gh-token 文件（内容为单行 token）。'
  );
}

/* ---------- 2. 从 remote 解析 owner / repo ---------- */
function parseRemote() {
  let url;
  try {
    url = execSync('git remote get-url origin', { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch (_) {
    throw new Error('未能读取 git remote origin，请先执行：git remote add origin <仓库地址>');
  }
  const m = url.match(/github\.com[:/]([^/]+)\/(.+?)(?:\.git)?$/i);
  if (!m) throw new Error('无法从 origin 解析 owner/repo：' + url);
  return { owner: m[1], repo: m[2] };
}

/* ---------- 3. 带重试的 API 调用 ---------- */
async function gh(token, method, url, body) {
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(API + url, {
        method,
        headers: {
          Authorization: 'token ' + token,
          'User-Agent': 'push-to-github-script',
          Accept: 'application/vnd.github+json',
          'Content-Type': 'application/json'
        },
        body: body ? JSON.stringify(body) : undefined
      });
      const text = await res.text();
      let data;
      try { data = JSON.parse(text); } catch (_) { data = text; }
      if (!res.ok) {
        if (res.status >= 500 && attempt < 3) {
          await new Promise(r => setTimeout(r, 1500));
          continue;
        }
        throw new Error(`${method} ${url} → HTTP ${res.status}\n${text.slice(0, 500)}`);
      }
      return data;
    } catch (e) {
      if (attempt < 3 && /fetch failed|ECONNRESET|ETIMEDOUT|socket/i.test(e.message)) {
        await new Promise(r => setTimeout(r, 1500));
        continue;
      }
      throw e;
    }
  }
}

/* ---------- 主流程 ---------- */
(async () => {
  const token = readToken();
  const { owner, repo } = parseRemote();
  const branch = process.env.BRANCH ||
    execSync('git branch --show-current', { cwd: ROOT, encoding: 'utf8' }).trim() || 'main';

  // 提交信息：优先命令行传入，其次用 git 最近一次提交的信息
  const msg = process.argv.slice(2).join(' ').trim() ||
    execSync('git log -1 --pretty=%B', { cwd: ROOT, encoding: 'utf8' }).trim();

  console.log(`仓库   : ${owner}/${repo}`);
  console.log(`分支   : ${branch}`);

  /* --- 若仓库不存在，用 API 创建（公开仓库） --- */
  try {
    await gh(token, 'GET', `/repos/${owner}/${repo}`);
    console.log('仓库   : 已存在');
  } catch (e) {
    if (/HTTP 404|Not Found/i.test(e.message)) {
      console.log('仓库   : 不存在，正在创建…');
      await gh(token, 'POST', '/user/repos', {
        name: repo,
        description: 'AI 围棋棋手：19 路标准围棋 · KataGo 职业引擎 · 自主学习',
        homepage: '',
        private: false,
        has_pages: true
      });
      // 等待仓库初始化完成
      await new Promise(r => setTimeout(r, 1200));
      console.log('仓库   : 创建成功');
    } else {
      throw e;
    }
  }

  /* --- 取文件清单（-z 避免中文路径被转义） --- */
  const listed = execSync('git ls-files -z', { cwd: ROOT, encoding: 'buffer' })
    .toString('utf8').split('\0').filter(Boolean);

  // 排除可能误入索引的 token 文件
  const files = listed.filter(f => !/^\.gh-token$/.test(f));
  console.log(`文件   : ${files.length} 个\n`);

  /* --- 确认分支存在；空仓库需先用 Contents API 造出首个提交 --- */
  let parentSha = null;
  try {
    const r = await gh(token, 'GET', `/repos/${owner}/${repo}/git/ref/heads/${branch}`);
    parentSha = r.object.sha;
    console.log(`[1/5] 基于现有提交 ${parentSha.slice(0, 8)} 追加`);
  } catch (e) {
    if (!/HTTP 404|HTTP 409|Git Repository is empty|Not Found/i.test(e.message)) throw e;
    const seed = files.includes('README.md') ? 'README.md' : files[0];
    if (!seed) throw new Error('仓库为空且本地无文件可提交');
    const buf = fs.readFileSync(path.join(ROOT, seed));
    const r = await gh(token, 'PUT', `/repos/${owner}/${repo}/contents/${encodeURIComponent(seed)}`, {
      message: '初始化仓库', content: buf.toString('base64'), branch
    });
    parentSha = r.commit.sha;
    console.log(`[1/5] 空仓库：已创建初始提交 ${parentSha.slice(0, 8)}`);
  }

  /* --- 上传 blob --- */
  console.log('[2/5] 上传文件内容…');
  const tree = [];
  for (const f of files) {
    const buf = fs.readFileSync(path.join(ROOT, f));
    const blob = await gh(token, 'POST', `/repos/${owner}/${repo}/git/blobs`, {
      content: buf.toString('base64'), encoding: 'base64'
    });
    tree.push({ path: f, mode: '100644', type: 'blob', sha: blob.sha });
    console.log(`      ✓ ${f.padEnd(24)} ${String(buf.length).padStart(8)} 字节`);
  }

  /* --- 建 tree --- */
  console.log('[3/5] 创建目录树…');
  const treeBody = { tree };
  try {
    const p = await gh(token, 'GET', `/repos/${owner}/${repo}/git/commits/${parentSha}`);
    if (p && p.tree && p.tree.sha) treeBody.base_tree = p.tree.sha;
  } catch (_) {}
  const newTree = await gh(token, 'POST', `/repos/${owner}/${repo}/git/trees`, treeBody);

  /* --- 建 commit --- */
  console.log('[4/5] 创建提交…');
  const commit = await gh(token, 'POST', `/repos/${owner}/${repo}/git/commits`, {
    message: msg, tree: newTree.sha, parents: [parentSha]
  });

  /* --- 更新分支引用 --- */
  await gh(token, 'PATCH', `/repos/${owner}/${repo}/git/refs/heads/${branch}`, {
    sha: commit.sha, force: false
  });

  /* --- 回读校验 --- */
  console.log('[5/5] 回读校验…');
  const remoteTree = await gh(token, 'GET',
    `/repos/${owner}/${repo}/git/trees/${branch}?recursive=1`);
  const rf = remoteTree.tree.filter(x => x.type === 'blob').map(x => x.path).sort();
  const lf = files.slice().sort();
  const same = JSON.stringify(rf) === JSON.stringify(lf);

  console.log('\n════════════ 推送完成 ════════════');
  console.log('  提交   : ' + commit.sha);
  console.log('  信息   : ' + msg.split('\n')[0]);
  console.log('  文件   : 远端 ' + rf.length + ' / 本地 ' + lf.length +
              '  ' + (same ? '✓ 一致' : '✗ 不一致'));
  if (!same) {
    console.log('    仅远端: ' + rf.filter(x => !lf.includes(x)).join(', '));
    console.log('    仅本地: ' + lf.filter(x => !rf.includes(x)).join(', '));
  }
  console.log('  地址   : https://github.com/' + owner + '/' + repo);
  console.log('══════════════════════════════════\n');
})().catch(e => {
  console.error('\n✗ 推送失败：' + e.message + '\n');
  process.exit(1);
});
