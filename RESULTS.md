# Results

Last updated: **2026-11-15**. Reconstruction, retrieval, segmentation, and efficiency CSVs are in. Kvasir retrieval is not bolded: every image has the label `polyp` (`label_note=constant_class`).

**Legend**
- **Bold** = best valid value of that metric within a dataset column
- `—` = planned, not run
- `n/a` = not in the eval plan
- Lower is better: L1, LPIPS, VRAM
- Higher is better: 5-NN, Recall@5, linear probe, mIoU, Dice, FPS

**Setup**
- Encoders: CLIP `openai/clip-vit-base-patch16`, DINOv2 `facebook/dinov2-base`, MAE `facebook/vit-mae-base`, SD-VAE encoder `stabilityai/sd-vae-ft-mse`
- Split: 500 images, 400/100, seed 42, same images for every encoder
- Cell order: reconstruction `L1 / LPIPS`; retrieval `5-NN / Recall@5 / linear probe`; segmentation `mIoU / Dice`
- A blurry CLIP or DINOv2 reconstruction is expected and still gets recorded

## Reconstruction

| Encoder | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|
| CLIP | 0.3217243504524231 / 0.5013773036003113 | 0.3035440289974213 / 0.4887631154060364 | 0.11862829148769378 / 0.2657417333126068 | 0.330153089761734 / 0.715012412071228 | 0.3026601994037628 / 0.4589316749572754 | 0.3418871510028839 / 0.5201385045051574 | 0.24478962600231172 / 0.34021524429321287 | 0.14491788685321808 / 0.28648699045181275 |
| DINOv2 | 0.29242592334747314 / 0.47191927671432493 | 0.2677614009380341 / 0.42736767053604124 | 0.11109522879123687 / 0.23925591468811036 | 0.17090079665184021 / 0.4987224197387695 | 0.2720553970336914 / 0.4121009635925293 | 0.2812949180603027 / 0.46442648887634275 | 0.20259564459323884 / 0.26973634123802187 | 0.13063336968421935 / 0.24974748849868775 |
| MAE | **0.15658967971801757** / **0.29712895154953** | **0.14454660415649415** / **0.2796846628189087** | **0.05506612434983253** / **0.13475578397512436** | **0.046274271607398984** / **0.0647217583656311** | **0.13793613910675048** / **0.2720661509037018** | **0.14923948407173157** / **0.2996176290512085** | **0.11445626676082611** / **0.19310839712619782** | **0.07731140404939651** / **0.1901787620782852** |
| SD-VAE | 0.16662634789943695 / 0.42263861894607546 | 0.15745071828365326 / 0.37941391706466676 | 0.061531281769275664 / 0.22734041571617125 | 0.2241334807872772 / 0.5877876138687134 | 0.15171439945697784 / 0.38139829874038694 | 0.15879027485847474 / 0.4228831791877747 | 0.12491800546646119 / 0.28621177434921263 | 0.09123415231704712 / 0.3022594332695007 |

Sources: `results/reconstruction/<encoder>__<dataset>.csv` for all 32 cells.

## Retrieval

| Encoder | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|
| CLIP | 0.9599999785423279 / 0.9800000190734863 / 0.97 | 0.5400000214576721 / 0.7599999904632568 / **0.62** | **0.8899999856948853** / 0.9300000071525574 / 0.88 | **0.8600000143051147** / **0.8999999761581421** / **0.84** | **0.7699999809265137** / 0.8999999761581421 / **0.75** | 0.800000011920929 / 0.8999999761581421 / 0.85 | 0.8500000238418579 / 0.8600000143051147 / 0.85 | 1.0 / 1.0 / 1.0 |
| DINOv2 | **0.9900000095367432** / **0.9900000095367432** / **0.99** | **0.550000011920929** / **0.7900000214576721** / 0.53 | 0.8700000047683716 / **0.9599999785423279** / **0.92** | 0.800000011920929 / **0.8999999761581421** / 0.82 | 0.699999988079071 / **0.9200000166893005** / 0.68 | **0.8500000238418579** / **0.9100000262260437** / **0.86** | **0.9100000262260437** / 0.9100000262260437 / **0.91** | 1.0 / 1.0 / 1.0 |
| MAE | 0.8500000238418579 / 0.9300000071525574 / 0.85 | 0.07000000029802322 / 0.30000001192092896 / 0.1 | 0.8799999952316284 / 0.949999988079071 / 0.89 | 0.7599999904632568 / **0.8999999761581421** / 0.69 | 0.4699999988079071 / 0.75 / 0.49 | 0.5400000214576721 / 0.7200000286102295 / 0.57 | 0.8199999928474426 / 0.9100000262260437 / 0.81 | 1.0 / 1.0 / 1.0 |
| SD-VAE | 0.20999999344348907 / 0.5799999833106995 / 0.23 | 0.019999999552965164 / 0.05999999865889549 / 0.02 | 0.5400000214576721 / 0.7799999713897705 / 0.41 | 0.20999999344348907 / 0.5 / 0.16 | 0.019999999552965164 / 0.15000000596046448 / 0.07 | 0.09000000357627869 / 0.23999999463558197 / 0.11 | 0.5699999928474426 / **0.9599999785423279** / 0.56 | 1.0 / 1.0 / 1.0 |

Sources: `results/retrieval/<encoder>__<dataset>.csv` for all 32 cells. The first row is the metric row above. The next 100 rows are the test image and its five neighbor ids. Kvasir is left unbolded because `label_note=constant_class`.

## Segmentation

| Encoder | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|
| CLIP | 0.9554035663604736 / 0.9771335124969482 | 0.29871082305908203 / 0.40677234530448914 | 0.44126465916633606 / 0.5736126899719238 | 0.8003414869308472 / 0.8823829889297485 |
| DINOv2 | **0.9719759821891785** / **0.9857643842697144** | **0.6660400032997131** / **0.7832863330841064** | **0.5756548643112183** / **0.7020895481109619** | **0.8305808305740356** / **0.9029970169067383** |
| MAE | 0.96807861328125 / 0.9837481379508972 | 0.295055091381073 / 0.4046798050403595 | 0.5106711387634277 / 0.6353628039360046 | 0.8078688979148865 / 0.8873670101165771 |
| SD-VAE | 0.6033130884170532 / 0.7459744215011597 | 0.037210751324892044 / 0.04456807300448418 | 0.186100035905838 / 0.2724975347518921 | 0.47836586833000183 / 0.5483120679855347 |

Sources: `results/segmentation/<encoder>__<dataset>.csv` for all 16 cells.

## Efficiency

Each cell is FPS / peak VRAM in MB. Batch size 1, 224×224, 50 warmup steps, then 50 timed steps on an A100. The peak counter is reset after warmup. The reconstruction and retrieval heads are the Imagenette checkpoints. The segmentation head is the Pets checkpoint.

| Encoder | Encoder alone | + reconstruction | + retrieval | + segmentation |
|---|---|---|---|---|
| CLIP | **193.98577829793402** / 345.8095703125 | **177.55006865729476** / 354.80859375 | **188.5435425026299** / 346.57080078125 | **178.04186397254603** / 354.80712890625 |
| DINOv2 | 184.5074035639345 / 348.587890625 | 167.23867177276995 / 357.9619140625 | 174.65832878299173 / 349.34912109375 | 167.27803010844883 / 357.96044921875 |
| MAE | 180.50517923272798 / **343.5** | 166.75017009345703 / **354.8037109375** | 174.48715984754983 / **344.26123046875** | 167.34873214606486 / **354.80224609375** |
| SD-VAE | 163.8045036920222 / 451.453125 | 156.0518515527855 / 456.36962890625 | 161.73930514632585 / 451.46826171875 | 156.5862846770861 / 456.3681640625 |

Sources: `results/efficiency/clip.csv`, `results/efficiency/dinov2.csv`, `results/efficiency/mae.csv`, `results/efficiency/sdvae.csv`. Jobs `20544801` through `20544804`.

## Coverage

`—` is an empty planned cell. `csv` means the result file exists. `n/a` means that task is not run on that dataset.

| Encoder | Task | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|---|
| CLIP | Reconstruction | csv | csv | csv | csv | csv | csv | csv | csv |
| CLIP | Retrieval | csv | csv | csv | csv | csv | csv | csv | csv |
| CLIP | Segmentation | n/a | n/a | n/a | n/a | csv | csv | csv | csv |
| DINOv2 | Reconstruction | csv | csv | csv | csv | csv | csv | csv | csv |
| DINOv2 | Retrieval | csv | csv | csv | csv | csv | csv | csv | csv |
| DINOv2 | Segmentation | n/a | n/a | n/a | n/a | csv | csv | csv | csv |
| MAE | Reconstruction | csv | csv | csv | csv | csv | csv | csv | csv |
| MAE | Retrieval | csv | csv | csv | csv | csv | csv | csv | csv |
| MAE | Segmentation | n/a | n/a | n/a | n/a | csv | csv | csv | csv |
| SD-VAE | Reconstruction | csv | csv | csv | csv | csv | csv | csv | csv |
| SD-VAE | Retrieval | csv | csv | csv | csv | csv | csv | csv | csv |
| SD-VAE | Segmentation | n/a | n/a | n/a | n/a | csv | csv | csv | csv |
