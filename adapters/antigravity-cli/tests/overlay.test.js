'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

function listen(server) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve(server.address().port));
  });
}

function close(server) {
  return new Promise((resolve) => server.close(resolve));
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

async function post(port, requestPath, body) {
  const response = await fetch(`http://127.0.0.1:${port}${requestPath}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  assert.equal(response.status, 200);
  return response.text();
}

function parseSse(text) {
  return text.split('\n').flatMap((line) => {
    if (!line.startsWith('data: ')) return [];
    return [JSON.parse(line.slice(6))];
  });
}

function responseText(candidate) {
  return (candidate.content?.parts || []).map((part) => part.text || '').join('');
}

test('Gemini and Cloud Code streams keep their distinct envelopes', async (t) => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'alfa-antigravity-test-'));
  const previousHome = process.env.HOME;
  const previousProfile = process.env.USERPROFILE;
  process.env.HOME = home;
  process.env.USERPROFILE = home;

  const upstreamRequests = [];
  const upstream = http.createServer(async (req, res) => {
    const payload = JSON.parse(await readBody(req));
    upstreamRequests.push({ url: req.url, payload, authorization: req.headers.authorization });
    if (payload.stream) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.end([
        `data: ${JSON.stringify({
          id: `stream-${upstreamRequests.length}`,
          object: 'chat.completion.chunk',
          created: 0,
          model: 'claude-haiku',
          choices: [{ index: 0, delta: { role: 'assistant', content: 'AGY_CLI_OK' }, finish_reason: null }],
        })}`,
        `data: ${JSON.stringify({
          id: `stream-${upstreamRequests.length}`,
          object: 'chat.completion.chunk',
          created: 0,
          model: 'claude-haiku',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
        })}`,
        'data: [DONE]',
        '',
      ].join('\n\n'));
      return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      id: 'response-1',
      object: 'chat.completion',
      created: 0,
      model: 'claude-haiku',
      choices: [{ index: 0, message: { role: 'assistant', content: 'AGY_CLI_OK' }, finish_reason: 'stop' }],
    }));
  });

  const proxy = require('../node_modules/free-antigravity-cli/dist/proxy.js');
  const shared = require('../node_modules/free-antigravity-cli/dist/proxy/shared.js');
  let proxyPort;
  t.after(async () => {
    await proxy.stopProxy();
    shared.stopCleanupInterval();
    await close(upstream);
    fs.rmSync(home, { recursive: true, force: true });
    if (previousHome === undefined) delete process.env.HOME;
    else process.env.HOME = previousHome;
    if (previousProfile === undefined) delete process.env.USERPROFILE;
    else process.env.USERPROFILE = previousProfile;
  });

  const upstreamPort = await listen(upstream);
  fs.mkdirSync(path.join(home, '.free-antigravity'), { recursive: true });
  fs.writeFileSync(path.join(home, '.free-antigravity', 'models.json'), JSON.stringify({
    models: [{
      name: 'models/claude-haiku',
      displayName: 'claude-haiku',
      provider: 'openai',
      apiKey: 'none',
      apiUrl: `http://127.0.0.1:${upstreamPort}/v1/chat/completions`,
      externalModelName: 'claude-haiku',
      maxRetries: 0,
      timeout: 5000,
    }],
  }));
  proxyPort = await listenProxy(proxy);

  const geminiRequest = { contents: [{ role: 'user', parts: [{ text: 'Reply exactly: AGY_CLI_OK' }] }] };
  const geminiEvents = parseSse(await post(
    proxyPort,
    '/v1beta/models/claude-haiku:streamGenerateContent',
    geminiRequest,
  ));
  assert.ok(geminiEvents.length >= 2);
  for (const event of geminiEvents) {
    assert.ok(Array.isArray(event.candidates));
    assert.equal(Object.hasOwn(event, 'response'), false);
  }
  assert.equal(geminiEvents.flatMap((event) => event.candidates).map(responseText).join(''), 'AGY_CLI_OK');
  assert.equal(geminiEvents.flatMap((event) => event.candidates).map(responseText).filter(Boolean).length, 1);

  const cloudEvents = parseSse(await post(proxyPort, '/v1internal:streamGenerateContent', {
    model: 'models/claude-haiku',
    request: geminiRequest,
  }));
  assert.ok(cloudEvents.length >= 2);
  for (const event of cloudEvents) {
    assert.ok(Array.isArray(event.response?.candidates));
    assert.equal(Object.hasOwn(event, 'candidates'), false);
  }
  assert.equal(cloudEvents.flatMap((event) => event.response.candidates).map(responseText).join(''), 'AGY_CLI_OK');

  const geminiResponse = JSON.parse(await post(
    proxyPort,
    '/v1beta/models/claude-haiku:generateContent',
    geminiRequest,
  ));
  assert.ok(Array.isArray(geminiResponse.candidates));
  assert.equal(Object.hasOwn(geminiResponse, 'response'), false);
  assert.equal(responseText(geminiResponse.candidates[0]), 'AGY_CLI_OK');

  assert.equal(upstreamRequests.length, 3);
  for (const request of upstreamRequests) {
    assert.equal(request.url, '/v1/chat/completions');
    assert.equal(request.payload.model, 'claude-haiku');
    assert.equal(request.authorization, undefined);
  }
  assert.deepEqual(upstreamRequests.map((request) => request.payload.stream), [true, true, undefined]);
});

function listenProxy(proxy) {
  return proxy.startProxy(0);
}
