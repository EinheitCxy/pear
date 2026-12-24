# HEI 商超饮料资产保真规则

核对日期 2026-12-18。覆盖 `robotics/_assets/RetailMJCF 2` 全部 11 款荷兰市场 PET。新增或替换商品时先按市场、口味、含糖版本、容量和包装版本确定身份。下表链接按口味和容量匹配，包装年份和批次尚未逐瓶核实。货架照片里的中国版商品另建记录。

## 逐款属性

每行链接为该规格的商品资料。瓶型、高度取自 `catalog.csv`，盖色和液体 RGB 取自对应 `bottle.xml` 的 `*_cap`、`*_drink`。RGB 是现有美术近似值，未经色彩标定。最后一列是待实拍验证的外观目标。全部保留透射，浑浊程度待测。

| SKU | 商品及规格 | shape | 高 mm | 盖色 | 液体 RGB | 观察重点 |
|---|---|---|---:|---|---|---|
| Coke375 | [Coca-Cola Zero 375 ml](https://www.action.com/nl-nl/p/3007082/coca-cola-zero/) | 23075 | 210.5 | 黑 | 0.139 0.038 0.014 | 深焦糖棕，逆光薄边红棕，保留小瓶肩部亮带 |
| REN2303-00395 | [Coca-Cola Original 1.5 L](https://www.ah.nl/producten/product/wi2800/coca-cola-original-taste) | 21383 | 314 | 红 | 0.139 0.038 0.014 | 深焦糖棕，宽瓶中心可近黑，薄边透光 |
| REN2304-00368 | [Fanta Orange 1.5 L](https://www.ah.nl/producten/product/wi2803/fanta-orange) | 24714 | 315 | 橙 | 1.0 0.549 0.0157 | 橙色，检查厚处漫透光和底部穿插 |
| REN2304-00381 | [Fanta Orange Zero 500 ml](https://www.jumbo.com/producten/fanta-orange-zero-sugar-0%2C5-l-479104FLS) | 21512 | 230 | 白 | 1.0 0.549 0.0157 | 橙色，验证小瓶透光与背景模糊程度 |
| REN2304-00382 | [Fanta Orange Zero 1 L](https://www.ah.nl/producten/product/wi511929/fanta-orange-zero-sugar) | 24716 | 278 | 白 | 1.0 0.549 0.0157 | 橙色，检查扭纹处折射和亮暗变化 |
| REN2304-00383 | [Fanta Orange Zero 1.5 L](https://www.ah.nl/producten/product/wi161329/fanta-orange-zero-sugar) | 24714 | 315 | 白 | 1.0 0.549 0.0157 | 橙色，与同瓶型含糖版分别测浑浊度 |
| REN2304-00385 | [Fanta Lemon Zero 1.5 L](https://www.ah.nl/producten/product/wi161332/fanta-lemon-zero-sugar) | 24714 | 315 | 黄 | 0.9216 0.851 0.0706 | 柠檬黄，验证是否需要降低饱和度和增加雾感 |
| REN2304-00386 | [Fanta Raspberry Zero 1.5 L](https://www.jumbo.com/producten/fanta-raspberry-zero-sugar-1%2C5-l-553438FLS) | 24714 | 315 | 浅灰 | 0.6078 0.0196 0.1647 | 莓红，薄边偏粉，核实红色透射与背景清晰度 |
| REN2304-00422 | [Fanta Orange 1 L](https://www.ah.nl/producten/product/wi130862/fanta-orange) | 24716 | 278 | 橙 | 1.0 0.549 0.0157 | 橙色，与同容量零糖版同光位比较 |
| REN2305-00064 | [Fanta Exotic Zero 1.5 L](https://www.ah.nl/producten/product/wi466974/fanta-exotic-zero-sugar) | 24714 | 315 | 绿 | 1.0 0.6039 0.0275 | 金橙色，独立校准，勿按绿盖染液体 |
| REN2305-00065 | [Fanta Lemon Zero 500 ml](https://www.jumbo.com/producten/fanta-lemon-zero-sugar-500-ml-432254FLS) | 21512 | 230 | 橙黄 | 0.9216 0.851 0.0706 | 柠檬黄，核对小瓶雾感及与大瓶不同的盖色 |

## 配方依据与限制

- 荷兰官方 [Original](https://www.coca-cola.com/nl/nl/brands/coca-cola) 和 [Zero](https://www.coca-cola.com/nl/nl/brands/coca-cola-zero-sugar) 均列 E150d。允许共用焦糖棕初值，分别标定吸收强度。保留资产版本的盖、标签和瓶型，官网改版时先核对批次。
- [荷兰 Fanta 配方](https://www.coca-cola.com/nl/nl/brands/fanta)中，Orange 和 Orange Zero 分别列 6.5% 和 4% 橙汁，均列胡萝卜素。Lemon Zero 列 6% 柠檬汁和稳定剂。Exotic Zero 列 4% 混合果汁及胡萝卜、红花浓缩物。分别检查散射，果汁比例无法直接换算成浑浊度。
- Raspberry Zero 依据上表 Jumbo 历史商品页，列有柠檬、覆盆子以及甘薯和胡萝卜浓缩物。不能用黑加仑或樱桃款代替。以上网页均未提供本批次的光谱透射或散射测量。

## 材质与几何

1. 保留 PET、液体、瓶盖、盖顶、标签各自的网格和材质。检查液面上方空气层、瓶底厚度、法线及穿插。标签沿原 UV 包裹，印刷区遮挡液体。不得降低整瓶 alpha 来模拟透光。
2. 当前 [Mitsuba 导出器](optics.py) 以 PET 1.57、液体 1.333 为估计折射率。离线 `volpathmis` 对封闭液体网格追踪光程，使用均匀介质和各向同性散射。MuJoCo 的液体 alpha 为 1。离线预览、实时 RGB 和深度分别验收。
3. 高保真目标为按光程衰减。对均匀清液以米计光程 d，逐通道拟合 T(d) = exp(-σₐ d)，σₐ 单位 m⁻¹。用多种已知厚度的平壁样品和空容器对照测线性透射，避开高光与曝光截断。浑浊饮料另测散射和背景对比损失。禁止把上表 RGB 或电商白底图直接当成定厚透射率。
4. 身份用目录 SKU 和 `source.json` 核对。部分条码已舍入，禁止据此合并。共享 shape 只复用几何。保留独立贴图、液面和 `physics.json`。1.5 L 芬达显示液体已有防穿插微缩。光学调整不得改变碰撞体、质量、重心、摩擦或抓取结果判据。
5. 其他货架资产按包装分流。透明水和雪碧先核实瓶壳着色，不能把包装绿色直接赋给液体。茶、果饮、乳饮分别检查吸收和散射。封闭金属罐保持遮光。单层照片贴图缺少独立液体界面，保留原外观并标记待拆层。仅有简称、无市场及规格的商品不得登记为已核实 SKU。

## 离线材质初值

以下均为美术参数，单位 m⁻¹。使用 `σₐ = 1 − ln(clamp(RGB, 0.001, 1)) / 0.065`，其中 0.065 m 是选定的调色尺度。底色和尺度均未经过透射测量。直射光按 `exp(−(σₐ + σₛ) d)` 衰减，散射光可从其他方向进入视线。Mitsuba 使用消光系数 `σₜ = σₐ + σₛ` 和单次散射反照率 `σₛ / σₜ`。清水对照保留折射，去掉整个内部介质。

| 同配方的各容量 | 散射系数 σₛ |
|---|---:|
| Coca-Cola Original、Zero | 0 |
| Fanta Orange | 8 |
| Fanta Orange Zero | 6 |
| Fanta Lemon Zero | 10 |
| Fanta Raspberry Zero | 2 |
| Fanta Exotic Zero | 7 |

新增液体材质时在 [optics.py](optics.py) 的 `_SCATTERING` 显式登记材质名前缀，保留 XML 的下划线。未登记时有色渲染会报错。相同配方先共享初值，通过光程自然产生不同瓶径的差异。后续以实测吸收和散射替换估计值。

## 上架验收

- 每款留存正面、侧面、逆光三组同机位实拍和渲染。锁定光源、曝光和白平衡，带灰卡及黑白条纹背景。比较肩部、瓶身无遮挡区和底部的色差、透射亮度比与条纹对比度。避开标签和镜面高光。看不出背景细节仍可能透光。
- 按 [README](README.md#retailmjcf-2-bottles) 的离线命令保留原始 PNG 和清水对照。清水对照只去除液体染色。检查零糖标识、瓶盖、标签背面、液面和三排遮挡。验收使用原图，不能用网页增亮或降噪结果代替。
- 每次更新记录 SKU、市场、批次、资料链接、瓶型、容量、盖色、液体、测量条件、单位和偏差。资料匹配、视觉近似、实测标定分开登记。当前 11 款均为资料匹配、视觉近似，实测标定待做。
