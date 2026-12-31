"""Deep learning (TensorFlow/Keras), data dan cara uji sama seperti latih.py. Tanpa tuning.
Di Mac Apple Silicon dengan tensorflow-metal, GPU dipakai otomatis. Pakai --cpu untuk membandingkan.
Default --ulang 1 (latih.py memakai 5x ulang), supaya cepat."""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf, keras
from keras import layers
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
NAMA = ["akurasi", "balanced_acc", "f1_macro", "auc"]

def blok(x, n):
    x = layers.BatchNormalization()(layers.Dense(n)(x))
    return layers.Dropout(0.2)(layers.ReLU()(x))

def deep_mlp():
    i = keras.Input((3,))
    x = blok(blok(blok(i, 64), 64), 32)
    return keras.Model(i, layers.Dense(1)(x))

def resnet(d=64):
    i = keras.Input((3,))
    h = layers.Dense(d)(i)
    for _ in range(3):
        h = layers.Add()([h, layers.Dense(d)(blok(h, d))])
    return keras.Model(i, layers.Dense(1)(layers.ReLU()(h)))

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
    return keras.Model(i, layers.Dense(1)(h[:, 0]))

def latih_prediksi(buat, Xtr, ytr, Xte, seed, epochs):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xtr)
    a = sc.transform(Xtr).astype("float32"); b = ytr.astype("float32")[:, None]
    m = buat(); opt = keras.optimizers.AdamW(1e-3, weight_decay=1e-4)
    loss = keras.losses.BinaryCrossentropy(from_logits=True)

    @tf.function(reduce_retracing=True)
    def langkah(x, y):
        with tf.GradientTape() as t:
            l = loss(y, m(x, training=True))
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))

    ds = tf.data.Dataset.from_tensor_slices((a, b)).shuffle(len(a), seed=seed).batch(64, drop_remainder=True).repeat(epochs)
    for x, y in ds:
        langkah(x, y)
    return tf.sigmoid(m(sc.transform(Xte).astype("float32"), training=False)).numpy().ravel()

def metrik(y, p):
    pred = (p >= 0.5).astype(int)
    return [accuracy_score(y, pred), balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro"), roc_auc_score(y, p)]

if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--ulang", type=int, default=1, help="ulangan 5-fold")
    arg.add_argument("--epochs", type=int, default=150)
    arg.add_argument("--cpu", action="store_true")
    arg = arg.parse_args()
    if arg.cpu:
        tf.config.set_visible_devices([], "GPU")
    print("TensorFlow", tf.__version__, "| GPU:", tf.config.get_visible_devices("GPU") or "tidak dipakai", flush=True)

    df = pd.read_csv(ROOT / "data" / "gabungan_indonesia.csv")
    X = df[["ph", "tds", "suhu"]].to_numpy(float)
    X[:, 1] = np.log1p(X[:, 1])
    (ROOT / "hasil").mkdir(exist_ok=True)
    hasil, mulai = [], time.time()
    for kelas in (2, 3):
        y = df[f"memenuhi_kelas{kelas}"].to_numpy()
        for nama, buat in (("DeepMLP", deep_mlp), ("ResNet", resnet), ("FTTransformer", ft_transformer)):
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=arg.ulang, random_state=42)
            acak = np.mean([metrik(y[te], latih_prediksi(buat, X[tr], y[tr], X[te], i, arg.epochs))
                            for i, (tr, te) in enumerate(cv.split(X, y))], 0)
            daerah = []
            for s, (tr, te) in zip(sorted(df.sumber.unique()), LeaveOneGroupOut().split(X, y, df.sumber)):
                r = metrik(y[te], latih_prediksi(buat, X[tr], y[tr], X[te], 0, arg.epochs))
                daerah.append(r)
                hasil.append({"kelas": kelas, "uji": f"daerah_baru:{s}", "model": nama, **dict(zip(NAMA, np.round(r, 3)))})
            hasil.append({"kelas": kelas, "uji": "acak_5fold", "model": nama, **dict(zip(NAMA, acak.round(3)))})
            pd.DataFrame(hasil).to_csv(ROOT / "hasil" / "perbandingan_tensorflow.csv", index=False)
            print(f"[{time.time() - mulai:5.0f}s] kelas {kelas} {nama:13s} acak bal_acc={acak[1]:.3f} auc={acak[3]:.3f}"
                  f" | daerah baru bal_acc={np.mean(daerah, 0)[1]:.3f}", flush=True)
