"""Terima data perahu lewat MQTT, nilai kondisi air, kirim level alarm balik ke receiver.

Masuk : <PREFIX>/<id_perahu>/data  {"lokasi":"sungai_ikan","ph":7.5,"suhu_c":23.4,"ec25_us":2294}
Keluar: <PREFIX>/<id_perahu>/alarm {"level":0|1|2,"skor":..,"penyebab":..}
SOS dan perahu terbalik ditangani node dan receiver, tidak bergantung pada server ini.
"""
import csv
import json
import os
from datetime import datetime

import paho.mqtt.client as mqtt

from kualitas import periksa
from model import FITUR, ROOT, Penilai

HOST = os.getenv("MQTT_HOST", "broker.hivemq.com")
PORT = int(os.getenv("MQTT_PORT", "1883"))
PREFIX = os.getenv("MQTT_PREFIX", "wq-nelayan-ubah-ini")
LOG = ROOT / "data" / "log_server.csv"
KOLOM = ["waktu", "perahu", "lokasi", *FITUR, "level", "skor", "penyebab", "kualitas"]

penilai = Penilai()


def saat_terhubung(client, userdata, flags, reason_code, properties):
    client.subscribe(f"{PREFIX}/+/data")
    print(f"terhubung ke {HOST}, menunggu {PREFIX}/+/data")


def saat_pesan(client, userdata, msg):
    perahu = msg.topic.split("/")[-2]
    try:
        bacaan = json.loads(msg.payload)
        for f in FITUR:
            bacaan[f] = float(bacaan[f])
        hasil = penilai(perahu, bacaan)
        hasil["kualitas"] = periksa(bacaan)
    except (ValueError, KeyError, TypeError) as e:
        print(f"{perahu}: pesan diabaikan ({e})")
        return
    client.publish(f"{PREFIX}/{perahu}/alarm", json.dumps(hasil), qos=1)
    baru = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, KOLOM, extrasaction="ignore")
        if baru:
            w.writeheader()
        w.writerow({**bacaan, **hasil, "perahu": perahu, "waktu": datetime.now().isoformat(timespec="seconds")})
    print(perahu, hasil)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = saat_terhubung
client.on_message = saat_pesan
client.connect(HOST, PORT)
client.loop_forever()
