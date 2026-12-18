# ml-wallpapers

機械学習の数式から作った壁紙です。
どの壁紙も、細い線、白から青のグラデーション、赤い点1つで構成しています。

サイズは2種類あります。

| フォルダ | サイズ | 用途 |
| --- | --- | --- |
| `wallpapers/` | 2880×1864 | MacBook Air 15インチ |
| `wallpapers/4k/` | 3840×2160 | 4K（16:9）のディスプレイ |

4K 版は縦横比が違うので、画像を引き伸ばさず、同じ構図を 16:9 に合わせて描き直しています。

## 壁紙

### 勾配降下法の軌跡

![勾配降下法の軌跡](previews/gradient-descent.jpg)

2変数の損失関数の等高線と、3つの最適化手法の軌跡を描いています。
背景の色は損失の値そのもので、損失が高いところが白、低いところが青です。
左下の勾配降下法は局所解で止まります。
左上の Momentum は最小点を一度通り過ぎてから戻り、右上の Adam はほぼ直線に下ります。
赤い点は大域的な最小点です。

ファイル：[2880×1864](wallpapers/gradient-descent.png)、[3840×2160](wallpapers/4k/gradient-descent.png)

### ガウス過程回帰

![ガウス過程回帰](previews/gaussian-process.jpg)

6つの観測点を条件にした事後分布から、関数を48本取り出して描いています。
白い線は事後平均です。
背景の色は予測分布の確率密度で、密度が高いほど青くなります。
観測点では線が1点に集まり、観測点から離れるほど広がります。
赤い点は観測点の1つです。

ファイル：[2880×1864](wallpapers/gaussian-process.png)、[3840×2160](wallpapers/4k/gaussian-process.png)

### Flow Matching の軌跡

![Flow Matching の軌跡](previews/flow-matching-3d.jpg)

時間 t を奥行きに取った3次元空間で、t = 0 のノイズ（2次元ガウス分布）が t = 1 のらせん状のデータへ移っていく軌跡を描いています。
軌跡は学習済みモデルの出力ではありません。
線形補間の確率パス x_t = (1 − t) x₀ + t x₁ について、このデータセットに対する周辺速度場を厳密に計算し、その ODE を数値的に解いて求めています。
モデル v_θ が学習で近似しようとする場を、そのまま描いたものです。
赤い点は、らせんの外側の腕にあるデータ点の1つです。

ファイル：[2880×1864](wallpapers/flow-matching-3d.png)、[3840×2160](wallpapers/4k/flow-matching-3d.png)

### 損失地形の中から見た勾配降下

![損失地形の中から見た勾配降下](previews/inside-the-gradient.jpg)

1枚目の損失関数を地形にして、Momentum の13回目の更新の位置から最小点の方向を見た風景です。
地形の高さと色は、損失の値で決めています。
白い線は、損失の等高線と、パラメータ空間 (θ₁, θ₂) の格子です。
画面の下から伸びる線は、この位置から先に Momentum がたどる経路で、最小点（赤い点）を一度通り過ぎてから戻ります。

ファイル：[2880×1864](wallpapers/inside-the-gradient.png)、[3840×2160](wallpapers/4k/inside-the-gradient.png)

経路を紺にした版もあります。

![経路を紺にした版](previews/inside-the-gradient-navy-path.jpg)

ファイル：[2880×1864](wallpapers/inside-the-gradient-navy-path.png)、[3840×2160](wallpapers/4k/inside-the-gradient-navy-path.png)

### Momentum SGD の軌跡の重ね描き

![Momentum SGD の軌跡の重ね描き](previews/sgd-hairs.jpg)

1枚目と同じ損失関数の上で、Momentum SGD（β = 0.992）を7,000回走らせ、その軌跡をすべて重ねて描いています。
開始点は、すべて左上の円の中に置いています。
勾配には時間方向に相関のあるノイズを加えているので、1本1本の軌跡はなめらかな曲線になります。
線1本の不透明度は6%で、色は線が重なった量だけで決まります（白、青、紺の順に濃くなります）。
谷に入ると軌跡の束がねじれながら細くまとまり、最小点のまわりでは行き過ぎては戻る動きが重なって、紺の芯になります。
赤い点は大域的な最小点です。

ファイル：[2880×1864](wallpapers/sgd-hairs.png)、[3840×2160](wallpapers/4k/sgd-hairs.png)

## 生成方法

Python 3 と C コンパイラが必要です。

```sh
pip install -r requirements.txt
./render_all.sh
```

`wallpapers/` と `wallpapers/4k/` に壁紙を、`previews/` に README 用の縮小画像を書き出します。
乱数のシードを固定しているので、同じ環境なら同じ画像になります。

4枚目の地形は `src/march.c`（ハイトフィールドのレイマーチング）で、5枚目の線の重なりは `src/splat.c`（線の密度の積算）で描画しています。
どちらも初回の実行時に `build/` へ自動でコンパイルします。
`march.c` は、OpenMP が使えるコンパイラなら並列で動き、使えないコンパイラ（macOS 標準の clang など）では1スレッドで動きます。

各スクリプトは `--size` で解像度を指定できます（省略すると 2880×1864）。

```sh
python3 src/sgd_hairs.py out.png --size 3840x2160
```

構図は高さを基準に決めているので、横長の画面では左右に描画範囲が広がります。
線の太さや点の大きさはピクセル単位で固定しているので、解像度を上げると、画面に対して相対的に細くなります。

## ファイル構成

| パス | 内容 |
| --- | --- |
| `src/landscape.py` | 1枚目、4枚目、5枚目で共有する損失関数と最適化手法 |
| `src/gradient_descent.py` | 勾配降下法の軌跡 |
| `src/gaussian_process.py` | ガウス過程回帰 |
| `src/flow_matching_3d.py` | Flow Matching の軌跡 |
| `src/inside_the_gradient.py` | 損失地形の中から見た勾配降下（`--path-color white` または `navy`） |
| `src/march.c` | 4枚目で使うレイマーチング |
| `src/sgd_hairs.py` | Momentum SGD の軌跡の重ね描き |
| `src/splat.c` | 5枚目で使う線の密度の積算 |
| `render_all.sh` | すべての壁紙（2サイズ）とプレビューを生成するスクリプト |

## ライセンス

[MIT License](LICENSE)
