# -*- coding: utf-8 -*-
"""
複数駅間版（`apex_ymulti_split.py`）用の Q ネットワーク。

既存 `model.QNetwork` は出力が `len(Actions)`＝3 に固定で、`apex2.py` と共用しているため変更しない
（CLAUDE.md の変更禁止方針）。ここでは**行動数を指定できる**同じ構造の網を用意する。

    走行用: QNetworkN(NUM_STATES, 3)   … 惰行 / 力行 / 制動
    停車用: QNetworkN(NUM_STATES, 2)   … 待機 / 発車

層の構成（512-256-128-64-32・ReLU・he_normal）は `model.QNetwork` と完全に同じにしてある。
"""
import tensorflow as tf
import keras.layers as kl


class QNetworkN(tf.keras.Model):
    def __init__(self, num_states, num_actions):
        super().__init__()
        self.num_states = num_states
        self.num_actions = num_actions
        self.input_layer = kl.Dense(512, activation="relu", kernel_initializer="he_normal")
        self.hidden_layer_1 = kl.Dense(256, activation="relu", kernel_initializer="he_normal")
        self.hidden_layer_2 = kl.Dense(128, activation="relu", kernel_initializer="he_normal")
        self.hidden_layer_3 = kl.Dense(64, activation="relu", kernel_initializer="he_normal")
        self.hidden_layer_4 = kl.Dense(32, activation="relu", kernel_initializer="he_normal")
        self.output_layer = kl.Dense(num_actions, kernel_initializer="he_normal")

    def call(self, x):
        x = self.input_layer(x)
        x = self.hidden_layer_1(x)
        x = self.hidden_layer_2(x)
        x = self.hidden_layer_3(x)
        x = self.hidden_layer_4(x)
        return self.output_layer(x)
