"""Deep learning (TensorFlow/Keras) untuk klasifikasi kualitas air: baik / cukup / buruk.
Data, label, dan cara uji sama dengan latih_kualitas.py. Tanpa tuning.
Di Mac Apple Silicon dengan tensorflow-metal, GPU dipakai otomatis (--cpu untuk membandingkan)."""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf, keras
from keras import layers
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
KELAS = ["baik", "cukup", "buruk"]

def blok(x, n):
    x = layers.BatchNormalization()(layers.Dense(n)(x))
    return layers.Dropout(0.2)(layers.ReLU()(x))

def deep_mlp():
    i = keras.Input((3,))
    x = blok(blok(blok(i, 64), 64), 32)
    return keras.Model(i, layers.Dense(3)(x))

def resnet(d=64):
    i = keras.Input((3,))
    h = layers.Dense(d)(i)
    for _ in range(3):
        h = layers.Add()([h, layers.Dense(d)(blok(h, d))])
    return keras.Model(i, layers.Dense(3)(layers.ReLU()(h)))

class Token(layers.Layer):
    """Tiap fitur jadi satu token, ditambah token CLS."""
    def __init__(s, d=32):
        super().__init__(); s.d = d
    def build(s, shape):
        acak = keras.initializers.RandomNormal(stddev=0.1)
        s.w = s.add_weight(shape=(3, s.d), initializer=acak)
        s.b = s.add_weight(shape=(3, s.d), initializer=acak)
        s.cls = s.add_weight(shape=(1, 1, s.d), initializer="zeros")
    def call(s, x):
        t = x[:, :, None] * s.w + s.b
        cls = tf.tile(s.cls, [tf.shape(x)[0], 1, 1])
        return tf.concat([cls, t], 1)

def ft_transformer(d=32):
    i = keras.Input((3,))
    h = Token(d)(i)
    for _ in range(2):
        a = layers.LayerNormalization()(h)
        h = layers.Add()([h, layers.Dropout(0.1)(layers.MultiHeadAttention(4, d // 4, dropout=0.1)(a, a))])
        f = layers.ReLU()(layers.Dense(d * 2)(layers.LayerNormalization()(h)))  # ReLU dipisah: ada laporan bug Metal
        h = layers.Add()([h, layers.Dropout(0.1)(layers.Dense(d)(layers.Dropout(0.1)(f)))])
    return keras.Model(i, layers.Dense(3)(h[:, 0]))

def latih_prediksi(buat, Xtr, ytr, Xte, seed, epochs):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xtr)
    a = sc.transform(Xtr).astype("float32")
    m = buat(); opt = keras.optimizers.AdamW(1e-3, weight_decay=1e-4)
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(reduce_retracing=True)
    def langkah(x, y):
        with tf.GradientTape() as t:
            l = loss(y, m(x, training=True))
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))

    ds = tf.data.Dataset.from_tensor_slices((a, ytr)).shuffle(len(a), seed=seed).batch(64, drop_remainder=True).repeat(epochs)
    for x, y in ds:
        langkah(x, y)
    return np.argmax(m(sc.transform(Xte).astype("float32"), training=False).numpy(), 1)

if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--ulang", type=int, default=5, help="ulangan 5-fold")
    arg.add_argument("--epochs", type=int, default=150)
    arg.add_argument("--cpu", action="store_true")
    arg = arg.parse_args()
    if arg.cpu:
        tf.config.set_visible_devices([], "GPU")
    print("TensorFlow", tf.__version__, "| GPU:", tf.config.get_visible_devices("GPU") or "tidak dipakai", flush=True)

    d = pd.read_csv(ROOT / "data" / "data_berlabel_lab.csv")
    X = d[["ph", "tds", "suhu"]].to_numpy(float)
    X[:, 1] = np.log1p(X[:, 1])  # TDS sangat miring
    y = np.select([d.memenuhi_kelas2 == 1, d.memenuhi_kelas3 == 1], [0, 1], 2).astype("int32")
    (ROOT / "hasil").mkdir(exist_ok=True)

    def uji(buat, splits):
        return float(np.mean([balanced_accuracy_score(y[te], latih_prediksi(buat, X[tr], y[tr], X[te], i, arg.epochs))
                              for i, (tr, te) in enumerate(splits)]))

    hasil, mulai = [], time.time()
    for nama, buat in (("DeepMLP", deep_mlp), ("ResNet", resnet), ("FTTransformer", ft_transformer)):
        acak = np.mean([uji(buat, StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) for s in range(arg.ulang)])
        baru = uji(buat, LeaveOneGroupOut().split(X, y, d.sumber))
        hasil.append({"model": nama, "acak": round(float(acak), 3), "daerah_baru": round(baru, 3)})
        pd.DataFrame(hasil).to_csv(ROOT / "hasil" / "evaluasi_deep_learning.csv", index=False)
        print(f"[{time.time() - mulai:5.0f}s] {nama:13s} acak={acak:.3f} daerah_baru={baru:.3f}", flush=True)
