"""Verify the model and web demo. Optionally export the measured matrix and patch views."""
import argparse
import base64
import io
import json
import sys
import os
import csv
import platform
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('project', nargs='?', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--export', type=Path, help='Save the matrix, plot data and G9 pixel reconstructions')
args = parser.parse_args()
root = args.project.resolve()
if not (root / 'test.py').is_file():
    raise SystemExit("Pass the directory containing test.py and openclip.npz")
sys.path.insert(0, str(root))
from test import Test
import numpy as np
from PIL import Image, __version__ as pillow_version


def summarize(scores):
    """打印每次查询的唯一命中项，另算与次高分的差距供离线分析。"""
    for i, row in enumerate(scores):
        order = lab.model.rank(row)
        best = order[0]
        gap = row[best] - row[order[1]]
        print(f'{i}: {best} {row[best]:.6f}   gap {gap:.6f}')


def compare(label, features, reference, scores):
    """输出特征相对参考值的最大绝对误差和各查询的首位候选下标。"""
    print(label, 'max abs', abs(features-reference).max(),
          'top1 indices', [int(model.rank(row)[0]) for row in scores])


def directional_loss(logits):
    """用双精度复算单向交叉熵，以配对矩阵的对角线为正确项。"""
    shifted = logits.astype('float64') - logits.max(1, keepdims=True)
    return np.mean(np.log(np.exp(shifted).sum(1))-shifted.diagonal())


if __name__ == '__main__':
    print(platform.platform(), platform.python_version(), np.__version__, pillow_version)
    if (root/'data.csv').is_file():
        with (root/'data.csv').open(encoding='utf-8-sig', newline='') as f:
            print('CSV records', sum(1 for _ in csv.DictReader(f)))
    lab = Test()
    lab.run()
    model = lab.model
    I, T = lab.images, lab.texts
    S = model.similarity(I, T)
    tokens = model.preprocess_text([r['text'] for r in lab.gallery])
    with np.load(root/'demo_data/reference.npz') as ref:
        print('token mismatch', (tokens != ref['tokens']).sum(), 'of', tokens.size)
        ri, rt = ref['image_embeddings'], ref['text_embeddings']
    for name, x, r in [('image',I,ri), ('text',T,rt)]:
        print(name, 'max abs', abs(x-r).max(), 'mean abs', abs(x-r).mean(),
              'norm error', abs(np.sqrt((x*x).sum(1))-1).max())
    print('matrix (image rows, text columns)')
    print(np.array2string(S, precision=6, max_line_width=140))
    assert all(int(model.rank(row)[0]) == i for matrix in (S, S.T) for i, row in enumerate(matrix))
    print('I2T'); summarize(S)
    print('T2I'); summarize(S.T)
    scale = np.exp(model.weights['logit_scale'])
    print('scale',scale)
    for z in [S*scale,S]:
        a, b = directional_loss(z), directional_loss(z.T)
        print('I2T, T2I, mean (FP64 reduction)', a, b, (a+b)/2)
    # Use single-query paths, as in the web demo.
    queries = ['At Island Pops, soursop and rum raisin ice creams are served beneath a sorbet of sorrel.',
               'ice cream', 'a panda', 'a bicycle', 'a painting', 'a museum conservator',
               'a person riding a bicycle', 'a red car', 'a car', 'a flock of birds']
    for q in queries:
        print(q)
        summarize(model.similarity(I,model.encode_text(q)).T)
    print('example ids',model.preprocess_text(queries[0]))
    print('long query last id',model.preprocess_text('ice cream '*100)[0,-1])
    print('short query output',lab.text_to_image(queries[0])[0]['article_id'])
    path = lab.image_root / lab.gallery[9]['image']
    with Image.open(path) as pic:
        print('image',path.name,pic.size)
    print(lab.image_to_text(path)[0])
    x = model.preprocess_image(path)
    encoder = model.image_encoder
    print('first pixel',x[0,:,0,0])
    print('patch 0 first four',encoder.patchify(x)[0,0,:4])
    # Controlled tests: change one operation at a time, without editing project files.
    original = encoder.patchify
    try:
        encoder.patchify = lambda batch: batch.reshape(batch.shape[0],49,3072)
        print('wrong patch 0 first four',encoder.patchify(x)[0,0,:4])
        print('patch mismatch', (original(x)!=encoder.patchify(x)).sum(), 'of',x.size)
        bad = encoder(x)
        compare('no patch transpose',bad,ri[9:10],bad@T.T)
        summarize(bad@T.T)
    finally:
        encoder.patchify = original
    correct = encoder(x)
    compare('restored',correct,ri[9:10],correct@T.T)
    # Reuse the same final hidden states to isolate pooling.
    enc = model.text_encoder
    for causal in [True, False]:
        h = enc.embed(tokens)
        for block in enc.blocks:
            h = block(h,causal=causal)
        h = enc.post_norm(h)
        eot = [row.tolist().index(49407) for row in tokens]
        print('eot indices',eot)
        for where in (['eot','last'] if causal else ['eot']):
            pooled = h[list(range(len(tokens))),eot] if where=='eot' else h[:,-1]
            y = pooled @ enc.projection
            y = y/np.sqrt((y*y).sum(1,keepdims=True))
            compare(f'causal={causal}, pool={where}',y,rt,y@I.T)


    # Check display pixels against the actual model input, not a browser resize.
    from patch_view import patch_views
    correct_view, wrong_view = patch_views(encoder, path)
    assert correct_view.size == wrong_view.size == (224, 224)
    np.testing.assert_array_equal(model.preprocess_image.to_tensor(correct_view), x)
    assert correct_view.tobytes() != wrong_view.tobytes()
    rgb = np.array(correct_view)
    tiles = encoder.patchify(rgb.transpose(2, 0, 1)[None])[0]
    for i, tile in enumerate(tiles):
        top, left = (i // 7) * 32, (i % 7) * 32
        np.testing.assert_array_equal(tile.reshape(3, 32, 32).transpose(1, 2, 0),
                                      rgb[top:top+32, left:left+32])
    print('PASS: 49 patches, row-major order and RGB crop')
    if args.export:
        out = args.export
        out.mkdir(parents=True, exist_ok=True)
        correct_view.save(out/'patch-correct.png')
        wrong_view.save(out/'patch-wrong.png')
        with (out/'similarity.csv').open('w', newline='', encoding='utf-8') as dest:
            writer = csv.writer(dest)
            writer.writerow(['image/text'] + [f'G{i}' for i in range(len(T))])
            for i, row in enumerate(S):
                writer.writerow([f'G{i}', *[f'{v:.9f}' for v in row]])
        # PGF loop records: column / row / measured cosine (no manual transcribing).
        cells = [f'{j}/{i}/{v:.6f}' for i,row in enumerate(S) for j,v in enumerate(row)]
        (out/'similarity.tex').write_text(
            r'\def\matrixcells{' + ',\n'.join(cells) + '}\n', encoding='ascii')
        print('Exported diagnostics to', out)

    # Exercise the same HTTP handlers as web_demo.py on an ephemeral local port.
    from web_demo import DemoHandler, ThreadingHTTPServer
    from threading import Thread, Lock
    from http.client import HTTPConnection

    def request(route, body=None, mime=None, expected=200):
        """向临时测试服务发送请求，核对状态码后返回解析的 JSON 或原始字节。"""
        conn = HTTPConnection(*srv.server_address, timeout=90)
        try:
            conn.request('GET' if body is None else 'POST', route, body,
                         {'Content-Type': mime} if mime else {})
            response = conn.getresponse()
            data = response.read()
            assert response.status == expected, (route, response.status)
            return json.loads(data) if response.getheader('Content-Type').startswith('application/json') else data
        finally:
            conn.close()

    with ThreadingHTTPServer(('127.0.0.1', 0), DemoHandler) as srv:
        srv.lab, srv.model_lock = lab, Lock()
        srv.photo_paths = {'/image/'+r['article_id']:lab.image_root/r['image'] for r in lab.gallery}
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            for route in ('/', '/style.css', '/app.js'):
                assert request(route)
            gallery = request('/gallery')
            assert [r['image'] for r in gallery] == list(srv.photo_paths)
            # Exercise both directions and a query whose best match changes.
            for kind, query, expected_index in [('text', queries[0], 1),
                                                ('text', 'a panda', 7),
                                                ('image', path, 9)]:
                if kind == 'text':
                    body, mime = query.encode(), 'text/plain'
                    scores = model.similarity(I, model.encode_text(query))[:, 0]
                else:
                    body, mime = query.read_bytes(), 'application/octet-stream'
                    scores = S[9]
                payload = request('/search/' + kind, body, mime)
                assert set(payload) == {'index', 'image', 'caption', 'headline', 'score', 'patches'}
                assert payload['index'] == expected_index == int(np.argmax(scores))
                np.testing.assert_allclose(payload['score'], scores[expected_index], atol=2e-6)
                item = lab.gallery[expected_index]
                assert payload['image'] == '/image/' + item['article_id']
                assert (payload['caption'], payload['headline']) == (item['caption'], item['headline'])
                photo_path = lab.image_root / item['image']
                assert request(payload['image']) == photo_path.read_bytes()
                source = photo_path if kind == 'text' else query
                for key, ref in zip(('correct', 'wrong'), patch_views(encoder,source)):
                    raw = base64.b64decode(payload['patches'][key].split(',')[1])
                    with Image.open(io.BytesIO(raw)) as photo:
                        np.testing.assert_array_equal(np.array(photo), np.array(ref))
                print('PASS: HTTP single match', kind, payload['index'], payload['score'])
            for route, body, mime in [('/search/text',b'   ','text/plain'),
                                      ('/search/image',b'bad','application/octet-stream'),
                                      ('/search/text',b'x'*4001,'text/plain'),
                                      ('/search/image',b'bad','text/plain')]:
                assert 'error' in request(route, body, mime, 400)
            print('PASS: invalid inputs rejected')
        finally:
            srv.shutdown()
            thread.join()

    def check_match(label, scores, expected):
        """核对单个查询的最高分下标并输出得分。"""
        best = int(model.rank(scores)[0])
        assert best == expected, (label, best, expected)
        print(f'{label}: G{best} {scores[best]:.8f}')

    def check_first_block(image):
        """复算 G1 图块 17 的注意力权重与首层残差。"""
        tokens = encoder.embed(image)
        patches = encoder.patchify(image)
        np.testing.assert_array_equal(patches[0, 17, 536::1024], image[0, :, 80, 120])
        projected = patches @ encoder.patch_weight.T
        print('G1 patch 17, position 18, embedded:', projected[0, 17, 0],
              encoder.position[18, 0], tokens[0, 18, 0])
        hidden = encoder.pre_norm(tokens)
        block = encoder.blocks[0]
        attn = block.attention
        normed = block.norm1(hidden)
        qkv = normed @ attn.qkv_weight.T + attn.qkv_bias
        q, k, v = [attn.split_heads(part) for part in np.split(qkv, 3, axis=-1)]
        dot = q @ k.swapaxes(-1, -2)
        scaled = dot / np.sqrt(np.float32(attn.head_dim))
        weights = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        context = weights @ v
        weight, value = weights[0, 0, 0, 18], v[0, 0, 18, 0]
        print('CLS to patch 17, head 0: dot, scaled, weight, V[0], contribution, context[0]',
              dot[0, 0, 0, 18], scaled[0, 0, 0, 18], f'{weight:.4%}',
              value, weight * value, context[0, 0, 0, 0])
        merged = context.transpose(0, 2, 1, 3).reshape(hidden.shape)
        update = merged @ attn.out_weight.T + attn.out_bias
        np.testing.assert_allclose(update, attn(normed), rtol=1e-5, atol=1e-6)
        residual = hidden + update
        expanded = block.norm2(residual) @ block.fc1_weight.T + block.fc1_bias
        act = block.gelu(expanded)
        delta = act @ block.fc2_weight.T + block.fc2_bias
        output = residual + delta
        np.testing.assert_allclose(output, block(hidden), rtol=1e-5, atol=1e-6)
        print('G1 CLS[0]: input, attention, residual, fc1, GELU, fc2, output',
              *(f'{a[0, 0, 0]:.6f}' for a in (hidden, update, residual, expanded, act, delta, output)))
        for layer in encoder.blocks[1:]:
            output = layer(output)
        vec = encoder.post_norm(output[:, 0]) @ encoder.projection
        print('G1 final CLS[0], projection[0], length:', output[0, 0, 0], vec[0, 0], np.linalg.norm(vec))
        np.testing.assert_allclose(vec / np.linalg.norm(vec), I[1:2], rtol=5e-4, atol=5e-5)

    def check_encoder_variants():
        """单独改变切块顺序或一侧掩码，核对各自对检索的影响。"""
        for query in ('ice cream', 'a cup of ice cream'):
            check_match(query, (model.encode_text(query) @ I.T)[0], 1)
        ids = model.preprocess_text('ice cream')
        h = enc.embed(ids)
        for layer in enc.blocks:
            h = layer(h, causal=False)
        end = ids[0].tolist().index(49407)
        text = enc.post_norm(h)[:, end] @ enc.projection
        scores = (text / np.linalg.norm(text)) @ I.T
        check_match('ice cream without text mask', scores[0], 4)
        print('G1 score without text mask:', scores[0, 1])
        images = np.concatenate([model.preprocess_image(lab.image_root / row['image'])
                                 for row in lab.gallery])
        check_first_block(images[1:2])
        check_match('G1 original', S[1], 1)
        check_match('G9 without transpose', (bad @ T.T)[0], 4)
        print('G9 paired score without transpose:', (bad @ T.T)[0, 9])
        check_match('G9 restored', (correct @ T.T)[0], 9)
        raw = images[1:2].reshape(1, 49, 3072) @ encoder.patch_weight.T
        wrong = np.concatenate([encoder.cls, raw], axis=1) + encoder.position
        for label, seq, causal in [('G1 without transpose', wrong, False),
                                   ('all images with causal mask', encoder.embed(images), True)]:
            h = encoder.pre_norm(seq)
            for layer in encoder.blocks:
                h = layer(h, causal=causal)
            features = encoder.post_norm(h[:, 0]) @ encoder.projection
            features /= np.linalg.norm(features, axis=-1, keepdims=True)
            scores = features @ T.T
            if causal:
                np.testing.assert_allclose(features, np.broadcast_to(features[:1], features.shape),
                                           atol=1e-6, rtol=1e-5)
                assert np.all(scores.argmax(axis=1) == 8)
                print('Max masked CLS vector difference:', abs(features - features[:1]).max())
            check_match(label, scores[0], 8 if causal else 4)

    check_encoder_variants()
