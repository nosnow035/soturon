# 珠算システム（Python版）— Claude Code 向けの引き継ぎ

**図解の札と説明の数をそろえた（2026-12-12、使う人「札の+10と説明の1を入れるもそろえて」）**：入門の手順パネル（`soroban\procedure_panel.py`）で、上の札（`terms`、ステップの位を 1 とした数：左の位の 1 珠は +10）と、下のカードの「① ○ を入れる／払う」（`CurrentMove.label`）がずれていた（札「②+10」なのにカード「② 1 を入れる」）。カードも札と同じ数にした：`build_state` で `mult = 10 ** max(0, st['col'] - c)` をかける。9+5 の②は「10 を入れる」（十の位）、17−9 の①は「10 を払う」、41+93 の十の位のステップで百の位は「10 を入れる」（札も +10）。ステップの位の中の手（「5 を払う」「7 を入れる」など）は前と同じ。下の行の「十の位 ／ 親指の腹で上げる」もそのまま。`test_offline.py` の 9 に、カードと札の 6 つの確かめ。2026-12-12 に `test_offline`（261）・`check_plans` は ALL OK。

**図解の「頭の中」：足すときは あわせて 10（5）、引くときは 10（5）から引いた残り（2026-12-12、使う人「頭の中のイメージは5+5で繰り上がるイメージじゃないの？」、そのあと 17−9 の図解に「このときは10-9は1という感じじゃない頭の中」）**：入門の右下の手順パネル（`soroban\procedure_panel.py`、[t] で なし→A: 図解→B: シンプル、`config.json` の `Tejunmode`）の「頭の中」の式。足すときは足す数とその相棒（補数）で 10 や 5 になる形：9+5 は「5 + 5 = 10」（前は「10 − 5 = 5」）、8+4 は「4 + 6 = 10」、5の補数の 4+1 は「1 + 4 = 5」。引くときは前と同じ 10 や 5 から引いた残りの形：17−9 は「10 − 9 = 1」、11−3 は「10 − 3 = 7」、6−3 は「5 − 3 = 2」、13−6 は「10 − 6 = 4」→ 1つ目を払ったあと（4 を入れる＝足す）「4 + 1 = 5」（前は「4 = 5 − 1」）。いちど引き算も「9 + 1 = 10」にしたが、使う人が 17−9 は「10 − 9 = 1」と言ったので引き算は戻した。下の文（「5 を払って 10 を入れる」など）と、6+7 の「7 = 5 + 2」「5 + 5 = 10」はそのまま。`_build_mental` だけを変えた。B: シンプルの「考え方：」も同じ式。`test_offline.py` の 9 に、この 9 つの式の確かめ（`procedure_panel.build_state(co4).mental.equation`）。`config.json` の `Tejunmode` は 2026-12-12 18:21 に使う人が [t] で `visual` にしていて、「手順パネルなし」の確かめ 3 つがそれを読んで FAIL したので、`test_offline.py` の 9 の始めで `Tejunmode` を `off` に固定した（図解の確かめのあいだだけ `visual`）。`config.json` の `visual` はそのまま。同じ日、`config.json` の `Fingercheck` を `show` → `log` にした（使う人「一番したに○○をしましたの表示をoffにできますか？」：指の判定は記録だけ、画面のいちばん下の「◎ 親指で一珠を入れました」と指の凡例の枠は出ない）。2026-12-12 に `test_offline`（255）・`check_plans` は ALL OK。

**手の下の位を読まない（列の右半分の穴を直した、2026-12-12、使う人「手がおおわれているときはその下の桁の処理はしないシステムがなくなっていない？普通に誤作動するんだけど」）**：ガード（`guard_update` の `covered`：手の形＋腕にかかる位は読まない）は残っていたが、「列の右半分」では `tick` がその `covered` から `half_how` が right か left の位をすぐに外していた。left＝指先がその位より左の位にある＝右手なら手のひらと小指の下の位なので、手の下の位を読んでいた（`coach\20261212_174055`：997455 を置くとき指先が十万の位で、千の位・一の位が 6 と読まれ `read` 906006、指先が千の位のとき 990116）。マスの CNN は手の下で確信度が低く GUARD_CONF（0.5）で止まっていたが、列CNN（1位−2位）は手の下でも高いことがあり、止まらなくなったと考えられる（カメラの画像は記録にないので確かめてはいない）。直した：外すのは、指先がその位の串より右に `Halfholdms` 続けていた位（`half_how` right かつ `_half_ok`）だけ。left の位は手がかかっていれば読まない。そのため右手で繰り上がって左の位へ移ったときは、もとの位は手のひらの下なので、手がその位から離れるまで終わらない（`Halfleft` は、その位が手にかかっていないとき、たとえば左手のときに効く）。`test_offline.py` の 8：繰り上がりは右手（終わらない、cur 120 のまま）と左手（Halfleft true なら終わる）、「120 を置く」で指先が百の位の串より右のとき手のひらの下の十の位が 6 と読まれても取らない（前は 160）→十の位の串より右で終わる。直す前の `coach.py` ではこの 2 つが FAIL（cur 420、cur 160）。2026-12-12 に `test_offline`（246）・`check_plans` は ALL OK。

**縦式の赤は2けたなら行ごと（2026-12-12、使う人「二けたのときはもう、足す二けた分は赤で表示していいと思います一桁ずつではなく、行ごとでいい」）**：入門の縦式で、足す数・引く数（2 行目）が 2 けた以上なら、足す・引くステップのあいだ 2 行目の数字を全部赤にする（41 + 93 なら「93」、70 − 61 なら「61」）。1 けたなら前と同じく、そのステップの位の数字だけ赤。`Coach._tate` の `red` は 2 行目の赤くする位置のリスト（前は 1 つの番号）、`render.draw_tate` は `k in red`。上の行の式（入門でない足し算など）の赤い数字（`_head_parts`）は変えていない。`test_offline.py` の 9：41 + 93・70 − 61 は全部のステップで [0, 1]、7 − 2 は [0]、描くと 9 も赤になること。2026-12-12 に `test_offline`（242）・`check_plans` は ALL OK。

**系統Aから 3 つ（2026-12-12、使う人「入門の0なんか最初に戻ているんですが」→ 3 つを「やってみてください」）**：フォルダは 12/06 に 2 つの流れに分かれていた。A＝`…縦式　CNNなし (1)`→`Downloads\珠算システムv9 python　独自判定　手順なし　縦式　CNNあり`→`…縦式　列CNN`、B＝`…CNNなし　列のみ`（12/06 15:21 に写した）→`…CNNあり　列のみ`→v10→v11→このフォルダ。A で 12/06〜12/07 にした次の 3 つが B になかったので、A の `coach.py`・`render.py`・`test_offline.py` から写した。①入門 #0「数を置く」も縦式の場所に（`_tate_problem` に `put`、`_tate` は b が空、`render.draw_tate` は数だけを足し算の 2 行のまん中の高さに。上の行の「1 を置く」は消える）。②正解のあいだ縦式の線の下に答え（`_tate` の `ans`、`draw_tate`）。③列のみで止まる 2 つ（`_column_check`：盤が今か先のどれかのステップの数なら、前のステップの盤・`S['from']` とその数とで違う列を見る。ステップが始まったときにもう入っていても列が空にならない、かけ算の 42 を続けて入れても先まで進む）。このフォルダでは ③ を「列の右半分」にも使う：同じ列で、列のみは手が `Columnreleasems` 離れたか、列の右半分は `_half_ok`（指先が串より右／左の位へ／手が盤にない）で見る。`test_offline.py`：8 に A の列のみの 2 つと、同じ 2 つの列の右半分版、9 の入門で #0 の縦式と、正解の答え（`draw_tate` で描けること）。2026-12-12 に `test_offline`（238）・`check_plans` は ALL OK。A にあって入れていないもの（使う人が選ばなかった）：遅れの測定（12/09）、九九を一回のステップで・MediaPipe の Crop・間違いの画像・小学生向けの間違い表示・fps の記録（12/10）、色の読み取りの閾値（12/06、CNN では使わない）、v9 列CNN の確信度撤廃など。

**列CNN 版（2026-12-10、使う人「もし列ごとのCNNを組み込めれるのであれば組み込んだバージョンを作成してください」）**：`Downloads\珠算システムv11 python　独自判定　手順なし　縦式　CNNあり　列の右半分　手指改良\（同じ名前の中のフォルダ）` を写した（`coach\` の記録・`tools\test_out` は写していない）。盤面は 1列まるごとから 0〜9 を答える CNN（`models\column_cnn.onnx`、研究フォルダ `D:\研究、レポート\珠算_操作完了検知\results\20261210_column_cnn`、そこの `tools\train_column_cnn.py`、テスト 432/432 列）で読む。`soroban\slot_reader.py` は `珠算システムv9 python　独自判定　手順なし　縦式　列CNN\soroban\cnn_reader.py` と同じ中身（ファイル名に column があるモデルは列ごとに読む `is_column`、入力 48×160、確信度＝1位−2位、`rod_from_digits` で 7マスの確率 `p_rod` も作るので描画と [c] はそのまま）。`config` `detect.Cnnmodel` = `models/column_cnn.onnx`。[c]（`Coach.calibrate`）は `detect.Calibmodel` = `models/slot_cnn.onnx`（`Detector.calib_model_path`）で列と段を合わせる：列ごとの CNN は列の全部の高さを見るので段を動かしても得点が変わらず、段を合わせられないため。速さ（2026-12-10、このPC、見本の写真、`slot_reader.read` 30回の中央値）：列 6.6 ms、マス 11.7 ms。`slot_reader.load` のキャッシュは 1 つなので、[c] のあと次の読み取りで列の CNN を読み直す。`Cnnmodel` を `models/slot_cnn.onnx` にすると v11 CNNあり と同じ読み。題「…手順なし・列CNN・手指改良・列の右半分」、窓「…column CNN…」、`session.json` `v11-python-own-colcnn-hands-halfright`。`test_offline.py` の 1：列の CNN で見本 2 枚、`p_rod` の形、[c] がマスの CNN で合うこと、そのあと列の CNN でまた読めること。2026-12-10 に `test_offline`・`check_plans` は ALL OK。本物のカメラではまだ確かめていない（学習データは同じ机・同じカメラ位置・同じ日の明かりだけ）。「…縦式　列CNN」（v9）にある確信度撤廃・かけ算の動画合わせ・2けたの九九の順番は、別の流れの変更なので入れていない。

**v11（2026-12-10、使う人がこの「列の右半分」版を作り「入れて」）**：v10 に足した親指・人差し指の判定（すぐ下の段落）をこのフォルダにも入れた。`soroban\finger_check.py` を写し、`coach.py`・`render.py`・`detector.py`・`config.py`・`config.json`・`__init__.py`・`tools\test_offline.py` に v10 と同じ変更を重ねた（「列の右半分」の部分はそのまま。`Coach.__init__` の `half_*` のあとに `fk`・`finger_msg`・`_fbuf`）。指の判定はステップの進み方を変えないので `halfright` でも同じに動く（`test_offline.py` の 10 の g：親指で一珠を入れ、指先が串より右に 0.5 秒→手が盤にあるままステップが終わり、親指 ok）。題・窓の名前・`session.json` の `version`（`v11-python-own-cnn-hands-halfright`）を v11 にした。`tools\samples` が空だった（`test_offline` が写真を読むところで止まる）ので、v10 から盤の写真 2 枚を写した。`test_offline.py` の 2 で `Operanddigits` を 1 に固定した：`config.json` が 6 桁だと、ステップ「十万の位に 6 を足す」で親指の絵のオレンジの輪を「間違いがないときオレンジなし」の確かめが数えて FAIL になっていた（もとの v11 でも同じ。プログラムのまちがいではない）。2026-12-10 に `test_offline`・`check_plans` は ALL OK。本物のカメラではまだ確かめていない。フォルダは使う人が作ったまま二重（外と中が同じ名前）。研究の記録 `coach\` はさわっていない。

**親指・人差し指の判定（2026-12-10、v10 に足した。使う人：「親指と人差し指の判定を2Dで足して」）**：`soroban\finger_check.py`。奥行き（z）は使わず、MediaPipe の画像の x, y だけ（2D）。親指の先（4 番）と人差し指の先（8 番）を AR マーカーの射影変換で盤の座標（1 桁 120 px × 480、五珠が上）に写す。ステップの動き（`groups(start, st)` の各 move）ごとに「押す指がいるはずの線」（`push_path`：棒にそって、珠を押す側のはしの 0.5 こま手前から、珠の動きの半分まで。一珠を入れる＝動く一珠の下のはし、一珠を払う＝上のはし、五珠を入れる＝五珠の上のはし、五珠を払う＝下のはし）を作り、カメラの 1 こまごとに、その線に近いほうの指先に 1 票（`Fingerreach` 0.6 列以内、もう一方より `Fingermargin` 0.1 列以上近いとき）。盤（`S['cur']`）でその動きが終わったと分かったときに 1 回だけ判定：票の多いほう、`Fingervotes` 2 票より少ないか同数なら unknown。正しい指は `coach_plan.FINGER`（一珠を入れる＝親指、ほかは人差し指。腹か爪かは 2D では見ない）。ご破算は判定しない。**ステップの進み方は変えない**（判定・ガード・列のみはそのまま）。`Coach._finger_track`（`tick` の最後。`pose['hands']` が新しいリストのときだけ数える＝カメラの 1 こまに 1 回）、`_finger_results`、`finger_note`。画面：`config` `coach.Fingercheck` = `show`（既定）で、題の下の注の行（y 668。注があるときは y 614）に「◎ 親指で一珠を入れました」（緑）／「△ 一珠を入れるのは親指です（いまは人差し指）」（オレンジ）を 3 秒、指の凡例のその指の行に同じ色の枠（`render.py`）。終わりの画面に「指：正しい N・ちがう M」。`log` は記録だけ、`off` はしない。記録：log.csv の `finger` 行（`ok:`／`ng:`／`unknown:`、票の数）、`fingers.csv`（こまごとの指先の盤座標・線までの距離・票。しきい値を本物の録画で合わせるため）、`session.json` の `finger_check`、done 行に指の数。[d] の検出窓に押す線（黄）、親指の先（オレンジの丸）、人差し指の先（青い丸）。`render._geom` は `finger_check.layout` を使う（同じ並び）。確認は `test_offline.py` の 10（親指で入れる→ok、人差し指で入れる→ng でもステップは進む、人差し指で払う→ok、6 を置くつまみ→両方 ok、近くに来ない→unknown、log・off、票の持ち越し）。2026-12-10 に `test_offline`・`check_plans` は ALL OK。**本物のカメラではまだ確かめていない**：カメラの向き（斜めから見ると指先が浮いた分ずれる）で `Fingerreach`・`Fingermargin` を `fingers.csv` を見て合わせること。左手の人差し指を盤に置いたまま（わり算）だと、その列の判定がまちがうことがある。

**このフォルダは「列の右半分」版（2026-12-10、v10「列のみ・手指改良」を写した。使う人「列を半分に割って、その列の半分より右にハンドトラックが0.5秒あれば処理をする」）**：`config.json` の `Completemode` が `halfright`。手が盤の上にあるときは、親指と人さし指の先（`Halftips` [4, 8]）がそのステップの位の真ん中（`Halfline` 0.5＝串）より右に `Halfholdms`（500 ms）続けていて、盤がめざす数ならステップが終わる（手のひらがまだその位にかかっていてよい）。指先が左の位へ移ったとき（繰り上がり）も同じ（`Halfleft` true）。手が盤にないときは列のみと同じ（`Columnreleasems`）。指先が真ん中を越えた位は、手のひらがかかっていてもガードで読む（`tick` の `covered` から外す。2026-12-12 から：`Halfholdms` 続けて串より右にいた位だけ。指先が左の位へ移ったときのもとの位は、手がかかっていれば読まない。いちばん上の段落）。手が2つあるときは、その位にいちばん近い指先の手で決める。`Coach._halfright`、`_track_half`、`_half_ok`、`_column_check`。log.csv の done_step は「half right: 百の位 right」（right／left／away）。デバッグの画面（`draw_overlay`）では、ステップの位に桃色の線。`session.json` は `v10-python-own-cnn-hands-halfright`、`half_hold_ms` など。`test_offline.py` の 8 の最後に「列の右半分」の部分。2026-12-10 に `test_offline` と `check_plans` は ALL OK。本物のカメラではまだ確かめていない。`Completemode` を `columnonly` にすれば前の列のみと同じ動き。研究の記録 `coach\` は写していない。

**このフォルダは v10「手指改良」版（2026-12-10、`珠算システムv9 python　独自判定　手順なし　縦式　CNNあり　列のみ` を写した）**：手の検出（`soroban\hands.py`）を `D:\研究、レポート\pythonハンドトラック\hand.py` と同じにした。MediaPipe Tasks `HandLandmarker`（VIDEO モード、タイムスタンプは `time.monotonic`）、モデル `models\hand_landmarker.task`（同梱。日本語パス対策で `model_asset_buffer` でバイト列として渡す）、しきい値 Detectconf 0.7・Presenceconf 0.5・Trackconf 0.5（v9 は 0.2・0.2）、左右ラベルごとに 3 こまの移動平均（`_Smoother`：Maxgap 6 こまで履歴破棄、手首が掌 1 つ分跳んだら破棄、同じラベルが 2 つなら平滑化しない）。`find()` の返り値は前と同じ (21, 2) の正規化座標のリスト。`config` `hands.Api` = `solutions` で v9 の `mp.solutions.hands` に戻せる。題・窓の名前・`session.json` の `version`（`v10-python-own-cnn-hands`、`hands_api`）を v10 にした。`coach\` は写していない。しきい値を上げたので、判定（`Minpoints` など、v9 は 0.2 前提）で手を見落とさないか、本物のカメラで確かめること。


**このフォルダは「CNNあり」版（2026-12-06、「列のみ」版のコピーを使う人の頼みで CNN に戻した）**：盤面は `slot_reader.read`（`models\slot_cnn.onnx`、珠算システムv6\…v8 縦式 から写した）で読み、`bead_reader` を照合と、CNN が失敗したときの代わりに使う。[c] は `slot_reader.calibrate`（CNN の位置合わせ。色は覚えない）。`config` `detect.Cnnmodel`、`Detector.model_paths()`。`color_reader.py` は render の `geometry_for`（位置）にだけ使う。題は「…手順なし・CNNあり」、`session.json` は `v9-python-own-cnn`、窓の題は「…column only, CNN」。`models\board_geometry_7.json` は v8 縦式の CNN の合わせで、色版のものは `board_geometry_7.color*.json`。`test_offline.py` の 1 は CNN で 2 枚読む（色の [c] の部分は消した）。2026-12-06 に `test_offline` と `check_plans` は ALL OK。本物のカメラではまだ確かめていない。下の「CNN なし」の段落は、もとのフォルダの説明。

**このフォルダは「列のみ」版（2026-12-06、`珠算システムv9 python　独自判定　手順なし　縦式　CNNなし` を写した）**：`config.json` の `Completemode` が `columnonly`、ウィンドウの題に「column only」。プログラムは元のフォルダと同じ（元のフォルダでも `Completemode` を `columnonly` にすれば同じ動き）。研究の記録 `coach\` は写していない。

**列のみの判定（2026-12-06、`Completemode` = `columnonly`）**：盤面の大枠（マーカーの中）に手があるかは見ない。ステップが終わるのは、そのステップの位（列）から手が離れて `Columnreleasems`（列のみ版は 150 ms）たち、盤がめざす数になっているときだけ（盤の読み取りは前のまま。列ごとの読みの自信 0.5・2回続けてを求めていたら、九九の2桁が同時に 0.5 を超えず先へ進めなかったので 2026-12-06 にやめた。手が盤から全部離れていても同じ。ご破算は全部の位）。`Coach._colonly`、`tick` の `done_ok`、`_column_check`。log.csv の done_step は「column only: free 百の位」。`column`（前からの、大枠＋列）と `board` はそのまま。`test_offline.py` の前のほうの部分は2回の読み取りで進めるので `Completemode` を `column` に固定し、列のみは 8 の部分で別に確かめる。

**v9（2026-12-05）**：使う人がフォルダ名を v9（…縦式　CNNなし）に変えたので、`VERSION_TEXT`（画面の題）・`config.json` の `window.Title`・`session.json` の `version`（`v9-python-own`）も v9 にした。コメントの「v8」は歴史（操作完了検知を外した版）なので残す。

**CNN なし（2026-12-05、珠算システムv7 フォルダ）**：盤面は [c]（全部 0、手を離す）で覚えた色のお手本と比べて読む（`soroban\color_reader.py`）。スロットごとに串の左右の色（Lab の a・b。明るさ L は使わない）を測り、桁・段ごとの「珠」「すき間」のお手本の近いほう。[c] はスロットの上下の位置を色の分かれ方（Fisher）で、左右の位置（串）を珠の左右対称（`rod_centres`、直線にそろえる）で探し、`board_geometry_<n>.json` に `colors` と `method: color` を書く。[c] の前は bead_reader で読む。`slot_reader.py` は位置の関数だけ残し、`Cnnmodel` は消した。dataset の 7 桁 150 枚で全部正しく読めた（README のいちばん上）。

**このフォルダは「縦式」版（2026-12-04、手順なし版を写した）**：入門の足し算・引き算（はじめは 1桁＋1桁 だけ。2026-12-05 から 1桁−1桁、2桁（13−6、#5 の 41＋93）も。2桁は式を少し小さく）では、上の式を出さず、左下に縦の式（`Coach._tate`、`render.draw_tate`）。題はその右へずれ、入らないときだけ小さくなる。

**入門の拡大（2026-12-05）**：入門で問題を解いているあいだ、左のそろばんの絵は右から `coach.Introcolumns`（4。0＝全部）の桁だけを描く（問題・盤面・間違いがもっと桁を使うときはそのぶん増える）。縦式の問題では絵が x=`INTRO_LEFT`（300）から始まり、その左に縦の式を大きく（64pt）置く。題は左下に戻る。`Coach.schema_geom`（`schema_geometry` の `show`・`left`・`first`）、`render._schema` の `cols`。カメラの AR はそのまま。

**珠算数字のフォント（2026-12-05）**：縦の式と、そろばんの絵の下の「いま」「めざす」の数字は `assets\fonts\SorobanTechLabNumbers-Medium.ttf`（SIL Open Font License。配るときは同じフォルダの `OFL.txt` も必ず入れる）。`text.font(size, face='num')`、`render.put_num`。ファイルがなければメイリオ。上の1行の式（`41 + 93 =`、`5 × 4 =` など、最初の「　　」の前で数字と記号だけのとき）も珠算数字（`render.head_runs`、メイリオの基準線にそろえる）。「問題 1 / 1」「ステップ」は、このフォントでは / が ÷ になるのでメイリオのまま。題・①の番号も前のまま。

**指の凡例は1行に1つ（2026-12-06）**：カメラの下の「親指で入れる」など3つを、横に並べず1行ずつ（`fingers.LEGEND_ROW` 44、文字 18pt まで）。その下の「緑：入れる…」の行は `Coach._show` の `drop`（`LEGEND_SIZE` の高さ）で下へずれる。`test_offline.py` の `right_empty` は y 600 から下を見る。

**上の行の式を大きく（2026-12-06）**：上の行が式で始まるとき（足し算・引き算・かけ算・わり算）、式は珠算数字 42pt（`render.FORMULA_PT`、空白はせまく）で左に、「問題 1 / 1」（わり算などは「ステップ」も）は 24pt の灰色で右はしに、同じ基準線で。かけ算は入門と同じくステップ数を出さない（`Coach._show`）。指の凡例が下まで伸びて「緑：入れる…」の行が y 554 より下になるときは、題と下の2行を x 668 までにして小さくする（`put_fit` の最小 15・14）。

**かけ算を絵で（2026-12-06、使う人が見せた教え方の画像のとおり）**：九九のステップ（`role` が `product`）では、左のそろばんの絵とカメラに、その九九の答えを入れる2桁（`kuku_col` とその右）を囲む緑の枠。枠の上に九九の答え（`08` など。1桁の答えの 0 は赤）、上の行の式のあとに九九の言い方（「にし**が**はち」、が は赤。`coach_plan.kuku_words`）。最初の九九だけ、枠の左に「スタート ▶」と青い位の名前（青い点線の箱はかけ算では出さない）。1桁の答えを1つ左（十の位側）に入れてしまったら、その列に赤い ✕（`Coach.kuku_view` の `wrong`）。九九ごとに枠が1つ右へ動く。題の下の青い行は最初の九九の「スタート：右から N けた目（百の位）」だけ（前の「…の 1 けた右」は出さない）。`render._kuku`、`_ar` の緑の枠。九九の答えは1桁ずつ1ステップ（「45 入れて1操作」にまとめたが、2026-12-06 に使う人の希望で1桁ずつに戻した）。

**ウィンドウの大きさに合わせてなめらかに（2026-12-06）**：OpenCV のウィンドウは 1280×720 の画面を点の間引き・くり返しで引きのばすので、ウィンドウが 1280×720 でないと細い字がかすれた。`main.fit_window` が `cv2.getWindowImageRect` の大きさに、縮めるときは INTER_AREA、のばすときは INTER_CUBIC で合わせてから `imshow`（形はそのまま、余りは黒）。かけ算の緑の枠の下の辺は `bot + 5`（位の名前に重ならない）。左の絵の緑の枠は一番うしろ（`_kuku(front=False)` をそろばんの枠より先に描く）、✕ だけ一番前（`front=True`）。

**最初の画面のそろばんの持ち方（2026-12-04）**：最初の画面だけ、左のからのそろばんの絵のかわりに `assets\hold_soroban.png`（使う人が用意した写真。背景は白く切り取りずみ）をそのまま出す（`render.draw_hold`）。

**このフォルダは「手順なし」版（デスクトップPCで 2026-12-03 に写した）**：入門の右下の手順（式・かっこ・頭の中の箱）のプログラムを消した。うすい矢印（B）のための `Coach.move_focus` だけ残す。ほかは元の `珠算システムv8 python　独自判定` と同じ。くわしくは README のいちばん上。

ノートパソコンの Claude Code で 2026-11-23〜12-03 にしたことのまとめ。このフォルダを開いた Claude Code が、前の流れを知らなくても続きができるように書いてある。

## このプログラム

- そろばん初心者に指の正しい動かし方を教える AR 指導ツール（卒業研究「リアルタイム算盤フィードバックシステム」、B4）。元は TouchDesigner 版（珠算システムv3）で、それを Python だけで動くようにしたもの。
- カメラで、ARマーカー（ArUco 0〜3）を四隅に貼った 7 桁のそろばんと手を見る。盤面を読み（v8 縦式の v7 フォルダは 2026-12-05 から CNN なし、色のお手本）、どの珠をどちらへどの指で動かすかを矢印で出す。v7 までは、手が盤（ROI）から離れて `Completems` たったら「操作完了」とする先行研究の検知も入っていた。**v8（このフォルダ）はそれを外し、ユーザー自身の判定（ガード＋列ごとの離脱）だけで動く**。
- 主なファイル：
  - `main.py`：ループとキー
  - `soroban\detector.py`：盤の検出、手が盤の上にあるか（`pose['inside']`、`pose['hands_on']`）、盤面の読み取り
  - `soroban\coach.py`、`coach_plan.py`：手順と判定、ガード
  - `soroban\render.py`：画面
  - `soroban\camera.py`：カメラ
  - `soroban\slot_reader.py`、`bead_reader.py`：盤面を読む
- 確認：`tools\test_offline.py`、`tools\check_plans.py`（カメラなし。最後に `ALL OK`）。

## 版の流れ（Downloads の中のフォルダ）

| フォルダ | 内容 |
| --- | --- |
| `研究システム\研究システム\珠算システムv3 python` | 最初の Python 版（足し算・引き算） |
| `珠算システムv3 python　四則演算\…v1` | かけ算（両落とし）・わり算。ここにだけある機能：`計測.bat`（ARマーカーの読み込み時間を `measure\` に記録）、[p] の操作完了パラメータ窓（`soroban\tuning.py`）、`--set section.Key=value` |
| v4 → v5 | v5 は間違いの指導を追加（`Wrongcoach`）。v4・v5 は別のパソコンで作られた |
| v6 | v5「間違い指摘なし」をもとに、列ごとの離脱を追加（`Completemode` = `column`、`Columnreleasems` 300、`Columnpad` 0.35）。v5〜v7 には計測と [p] は入っていない |
| v7 入門モード | v6 に入門モードを追加（2026-12-03）。`Operation` = `intro`、`Lesson` 0〜5（キー [0]〜[5]、[o] の最初）。YouTube『親子で学べるそろばん』#0〜#5（`Downloads\0_5.md` のまとめ）にそったレッスン。中身は `soroban\lessons.py`：問題を技（直接／5の補数／10の補数／両方 combo）で分けて選び、各ステップに `hint`（題の下の1行の言葉。`hint2` は使わず、いつも空）を付ける。#0 は op `put`（ご破算 → 置く）。確認は `check_plans.py` と `test_offline.py` の「入門」の部分。言葉は動画の「そろばん 計算表」の言い方（「4は 5をたして 1をひく」「7は 3をひいて 10をたす」）。ご破算・置くのステップには言葉を出さない。#0 は 1〜9 の順。入門では画面の上にステップ数を出さない。指の凡例は `fingers.legend()` で指の絵3枚＋文字から作る（`finger_draw_legend_guide.png` は削除）。**カメラをなめらかに**：`main.py` の `Processing` が手・検知・指導・画面を別スレッドで作り（`lock` で守る）、表は `render.compose_live` でカメラの部分だけ最新の映像に入れかえる（画面 3→20 こま/秒） |
| **v8 独自判定（このフォルダ）** | v7 から、先行研究（吉村・松田 2026）の操作完了検知を外した（2026-12-03）。`detector.py` の IDLE/OPERATING/CANDIDATE/COMPLETE、`Completems`、`on_complete`、画面の完了回数とバーをなくし、`_hands_on_board()` で「手が盤の上にあるか」（`pose['inside']`、`pose['hands_on']`）だけを出す。ステップの判定はガード（0.25 秒）と列ごとの離脱だけ（v7 でも指導は COMPLETE を使っていなかったので、動きはほぼ同じ）。MediaPipe はガードに使うので残す。`session.json` は `version: v8-python-own`、`judgement`、`guard_settle_s`。確認は `test_offline.py` の 1 の部分（hands_on／hands away／読み取り）。**入門の手順の式と、いまの番号**（デスクトップPCで 2026-12-03、北川・鈴木 インタラクション2022 図7 を参考）：入門の足す・引くのステップで、凡例の下に `6 + 7 → ①+2 ②−5 ③+10`（番号＝矢印の番号、＋緑／−桃、いまは黄色の枠、終わりは灰色＋✓、10の補数はかっこで「3をひく」「10をたす」）。`coach_plan.formula_terms`、`Coach.formula`、`render.draw_formula`。あとの番号の矢印は `render._focus` で 30% にうすく（`_schema`／`_ar` を2回描いて重ねる）。**頭の中**（同じ日、使う人の希望）：入門だけ、題の下の計算表の1行（「7は 3をひいて 10をたす」）を出さず、かわりに5の補数・10の補数のステップで、式の下に点線の「頭の中」の箱（例 3＋4「5 − 4 = 1 だから、5 をたして 1 をひく」、6＋7 は論文の考え方「7 は 5 と 2：2 をたして、5 は頭の中に」「頭の中の 5 + 5 = 10 だから、5 をひいて 10 をたす」）。`coach_plan.head_lines`、`render.panel_layout`。手順パネルにはこれ以上足さない（使う人の希望）。README の「入門モード：手順の式と、いまの番号」 |

## どのパソコンでも動かす仕組み（2026-12-02）

前の `run.bat` は、パソコンに `uv` が入っている前提だった。そのため、入っていないパソコンでは「'uv' は、内部コマンドまたは外部コマンド…として認識されていません」で止まっていた。今は次のとおり。

- **`起動.bat` → `tools\launch.ps1`**。新しい版を作るときも、この2つを必ずコピーすること。
  - 入れる場所（BASE）は `%LOCALAPPDATA%\soroban_coach_v3\`（`uv\`、`python\`、`venv\`、`cache\`）。v3〜v6 で共通。
  - ユーザー名に日本語が入っているときは `C:\Users\Public\soroban_coach_v3`。MediaPipe は、日本語を含むパスから手のモデルを読めないため。
  - `SOROBAN_HOME` で BASE を変えられる（テスト用）。
  - uv は BASE\uv の自前のものを必ず使う。なければ astral.sh のインストーラで入れる（`UV_INSTALL_DIR`、`UV_NO_MODIFY_PATH=1`）。パソコンの PATH にある uv は、入れられなかったときだけ使う。
  - `uv run --frozen --python 3.12 main.py`。ARM の Windows では `--python cpython-3.12-windows-x86_64-none`（MediaPipe に ARM 用がないため）。
  - `launch.ps1 offline-test` は `動作確認.bat` から呼ばれる。`launch.ps1 uninstall` は `アンインストール.bat` から呼ばれる。
  - **フォルダに `offline\wheels` があればオフライン版**として動く。`UV_OFFLINE=1` にして、`offline\uv\uv.exe` と `offline\python\cpython-3.12.*` を BASE に写す。`uv venv` で venv を作り、`uv pip install --no-index --find-links offline\wheels -r offline\requirements.txt` で入れる。実行は `venv\Scripts\python.exe main.py` で直接行う。
- 依存は `pyproject.toml` と `uv.lock` で固定（mediapipe 0.10.21、opencv-contrib-python 4.11.0.86、numpy<2、pillow）。wheel は 26 個。
- **カメラ**（`soroban\camera.py`）：
  - `config.json` の `camera.Source` は 1（ノートPC＋USBカメラ向け）。
  - 起動したときに、そのカメラが開けない（6 秒）か、3 秒たっても映らないと、0〜3 の番号を順に試す。映ったカメラは `config.json` に書く（`camera.Autoswitch` で止められる）。
  - [v] で手動で切り替えられる。
  - 指導中にカメラが外れても、別のカメラには切り替えない。
  - 最初の画面に「カメラ N　ちがうカメラなら [v] で切り替え」と出る。
  - カメラを開くのはスレッドの中なので、画面は固まらない。試しているあいだ、OpenCV の警告は `cv2.setLogLevel` で隠す。
- `README.md` の「起動のしかた」と、`はじめにお読みください.txt` に、使う人向けの説明がある。

## パッケージ化は「頼まれたときだけ」（ユーザーの希望）

zip を作る道具は、フォルダに置かない。頼まれたら、その場で作って、終わったら消す。

1. **ふつう版**：`<フォルダ名の空白を _ に>_<yyyyMMdd>.zip`
   - 入れないもの：`coach\`、`measure\`、`__pycache__`、`test_out`、`venv`、`.venv`、`.git`、`offline`、`snapshot*.png`
   - `[IO.Compression.ZipFile]` を UTF-8 で使い、中のパスは `/` で区切る。PS 5.1 の Compress-Archive は `\` になるので使わない。
2. **オフライン版**：`<名前>_offline_<日付>.zip`（約 270 MB）。`offline\` に次のものを入れる。
   - `uv\uv.exe`
   - `python\cpython-3.12.x-windows-x86_64-none`：BASE\python から写す。ジャンクション（リパースポイント）は除く。
   - `requirements.txt`：`uv export --frozen --no-hashes --no-emit-project --no-dev --format requirements-txt`
   - `wheels\`：一時 venv に pip を入れて、`pip download --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp -r requirements.txt`
   - wheel は無圧縮、ほかは Fastest で zip にする。
3. 置き場所：プロジェクトの1つ上の `配布用\`
4. **確かめ方**：
   - zip を `C:\Users\Public\…` に展開し、`SOROBAN_HOME` を新しい空のフォルダにする。
   - オフライン版は `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` を `http://127.0.0.1:9` にして、ネットワークを止める。
   - `動作確認.bat` で `ALL OK` が2回出て、最後に「すべて OK」と出ること。
   - `起動.bat --snapshot 6 --source tools\samples\0003_2346727.png` が終了コード 0 で終わること。
5. 片付け：テスト用フォルダ、`%LOCALAPPDATA%\pip\cache`（ダウンロードで約 290 MB たまる）、`__pycache__`、`tools\test_out`。

## はまったところ

- **PowerShell 5.1**：`$x = if (...) { @('--frozen') }` と書くと、配列が文字列になる。`& uv run @x` で1文字ずつ渡ってしまい、`uv run -`（標準入力から読む）として何もせずに終了コード 0 になる。偽の「OK」になったことがある。配列は `$x = @(); $x = @('--frozen')` のように直接代入する。
- `.bat` は ASCII と CRLF だけで書く。日本語が要るものは `.ps1`（UTF-8 BOM つき）に書き、`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\launch.ps1" %*` で呼ぶ。`%*` の `=` はそのまま渡る（確認済み）。
- `cmd /c` で、引用符つきのパスとほかの引用符つきの引数を一緒に渡すと、パスが壊れる。PowerShell から `& "…\起動.bat" args` で呼ぶ。
- Claude デスクトップアプリの中では、`%LOCALAPPDATA%` への書き込みが仮想化されることがあり、uv の Python のジャンクション作成で失敗した。テストは `SOROBAN_HOME=C:\Users\Public\…` で行う。
- `config.json` を書くときは、そのキーの値だけを正規表現で書きかえる。`_` で始まるメモの行、順番、BOM はそのまま残す（`soroban\config.py` の `save_value`）。
- このノートPCのカメラ：0 は内蔵カメラ（真っ暗、または最初に開くのが遅い）、1 は USB の C920/C922。

## 研究の情報（実験計画を考えるとき）

- 先行研究：吉村・松田「珠算学習支援システムのための映像分析に基づく操作完了検知手法の提案」（IPSJ MBL-119, 2026。手の離脱 300 ms）、AbaCaaS（松田, IJABC 2024。書画カメラ、7 桁で 95.0%）、北川・鈴木（インタラクション 2022、プロジェクション）。**どれもプログラムは公開されていない**（cocolabJP の GitHub にあるのは Web サイトだけ）。
- 比べるときは、先行手法を自分のシステムの設定で再現する（`Completems` 300、ガードなし）。v7（先行研究の検知あり）と v8（なし）を使い比べることもできる。同じ録画で比べるには、録画と再処理の機能を作る必要がある（まだ作っていない）。
- 測った値（四則演算版、このノートPC）：ARマーカーの検出 約 20 ms、CNN の盤面読み取り 約 180 ms。手が盤にないと、ほぼ毎フレーム読むので、1秒に 2.5〜3 回の処理まで落ちる。GPU は Intel UHD だけ。MediaPipe（Windows）は CPU でしか動かない。

## ユーザーについて

- 日本語でやりとりする。説明は、わかりやすい言葉で、何を直したか・何を確かめたかをはっきり書く。
- 研究のデータ（`coach\` の記録）は、勝手に消さない。
