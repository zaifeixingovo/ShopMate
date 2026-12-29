from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from sqlalchemy import select

from .database import SessionLocal, upgrade_schema
from .models import DemoOrder, DemoProduct, KnowledgeEntry, utcnow

KNOWLEDGE = [
    {
        "title": "配送时效与运费",
        "category": "配送政策",
        "keywords": ["邮费", "快递费", "包邮", "发货", "物流"],
        "content": "订单实付满 99 元可享普通快递包邮；未满 99 元的普通订单收取 8 元运费。偏远地区可能产生额外费用，下单页结算金额为准。现货订单通常在付款后 1 个工作日内发出。",
    },
    {
        "title": "退货与退款规则",
        "category": "售后政策",
        "keywords": ["退款", "退货", "退换", "七天无理由", "售后"],
        "content": "商品签收后 7 天内可申请七天无理由退货，商品需保持完好且配件齐全。定制商品及已拆封的个人护理类商品不支持无理由退货。退款申请需要人工审核；本演示系统不会自动提交或承诺退款到账时间。",
    },
    {
        "title": "订单发票申请",
        "category": "发票服务",
        "keywords": ["发票", "开票", "电子票", "抬头"],
        "content": "订单完成后可在订单详情中申请电子普通发票。个人抬头填写姓名，企业抬头需填写公司名称和纳税人识别号。发票通常在申请审核通过后的 3 个工作日内发送至预留邮箱。",
    },
    {
        "title": "商品质量问题处理",
        "category": "售后政策",
        "keywords": ["质量", "损坏", "故障", "维修", "换货"],
        "content": "收到商品存在质量问题时，请保留商品、包装及问题照片，并联系人工客服登记。客服会根据商品类型安排换货、维修或退款审核；在核验前不要寄送到非官方地址。",
    },
    {
        "title": "修改收货地址",
        "category": "订单服务",
        "keywords": ["地址", "改地址", "收件人", "手机号"],
        "content": "订单尚未发货时，可联系人工客服尝试修改收货信息。订单进入发货或运输状态后通常无法更改地址，请联系承运方或人工客服核实。系统不会在未核验身份时直接改写订单信息。",
    },
    {
        "title": "商品保修范围",
        "category": "商品服务",
        "keywords": ["保修", "质保", "维修期", "保修多久"],
        "content": "不同商品的保修期限和范围以商品详情页及随箱保修卡为准。人为损坏、未经授权拆修及耗材通常不在免费保修范围内；需要核对具体商品时请提供订单号并联系人工客服。",
    },
    {
        "title": "服装尺码选择与测量",
        "category": "商品选购",
        "keywords": ["尺码", "身高", "体重", "胸围", "腰围", "怎么选码"],
        "content": "商品尺码表以详情页所列的衣长、胸围、肩宽、腰围等平铺尺寸为准。建议用软尺测量现有合身衣物并与尺码表对比；身高和体重只能用于初步参考，不能保证合身。不同款式版型存在差异，介于两个尺码之间时可联系人工客服核对具体商品尺寸。",
    },
    {
        "title": "颜色与商品图片说明",
        "category": "商品选购",
        "keywords": ["颜色", "色差", "图片", "实物", "黑色", "白色"],
        "content": "商品颜色以所选规格和收到的实物为准。不同显示器、亮度及拍摄光线可能造成轻微色差；如对颜色有严格要求，请先查看商品详情图片或联系人工客服确认。演示商品目录记录了颜色选项，但不代表真实店铺实物照片或实际销售库存。",
    },
    {
        "title": "服装版型与面料信息",
        "category": "商品选购",
        "keywords": ["版型", "宽松", "修身", "面料", "成分", "厚薄"],
        "content": "版型、面料成分和厚薄以对应商品详情记录为准。宽松、直筒等描述是款式信息，不等同于穿着效果保证。当前演示目录只展示录入的商品描述，不提供未录入的面料比例或人体试穿结论。",
    },
    {
        "title": "服装洗涤与护理建议",
        "category": "商品服务",
        "keywords": ["洗涤", "清洗", "护理", "褪色", "缩水", "晾晒"],
        "content": "清洗前请查看衣物内侧洗涤标签，并按标签说明选择水温、洗涤方式和晾晒方法。深浅色衣物建议分开清洗；针织、羽绒及特殊面料不要仅依据通用建议处理。未提供具体护理标签时，客服不推断商品可否机洗或烘干。",
    },
    {
        "title": "换货申请流程",
        "category": "售后政策",
        "keywords": ["换货", "换尺码", "换颜色", "更换规格", "换一件"],
        "content": "需要更换尺码或颜色时，请先提交订单号、商品和目标规格，由客服核对商品状态、目标规格库存及售后条件。换货申请需人工确认；在收到确认前不要寄往非官方地址。演示系统不会自动创建真实物流单或扣减库存。",
    },
    {
        "title": "退货商品状态要求",
        "category": "售后政策",
        "keywords": ["退货条件", "吊牌", "包装", "试穿", "影响二次销售"],
        "content": "七天无理由退货需在签收后 7 天内申请，商品及附件应保持完好，不影响二次销售；吊牌、包装和赠品等要求以店铺审核规则为准。试穿不等于可随意穿着或清洗。存在质量问题时请保留照片并联系人工客服，不要先寄到非官方地址。",
    },
    {
        "title": "发货前取消订单",
        "category": "订单服务",
        "keywords": ["取消订单", "撤销订单", "没发货", "订单取消"],
        "content": "订单尚未进入发货流程时可提交取消申请，是否成功需根据订单状态和店铺审核结果确认。已发货订单通常不能直接取消，应联系承运方或客服处理。演示系统只记录模拟申请，不会触发真实支付退款。",
    },
    {
        "title": "库存与商品规格确认",
        "category": "商品选购",
        "keywords": ["库存", "尺码库存", "颜色库存", "有货吗", "缺货", "补货"],
        "content": "库存按商品、颜色和尺码规格分别记录；总库存是所有规格库存之和。页面显示的演示库存不锁定商品，也不代表真实店铺库存。某一规格暂无库存时可咨询客服是否有补货计划，系统不会承诺补货日期。",
    },
    {
        "title": "订单状态与物流更新",
        "category": "订单服务",
        "keywords": ["物流状态", "揽收", "物流更新", "签收", "快递轨迹"],
        "content": "订单处理中、已发货、运输中和已送达等状态以订单记录为准。物流轨迹可能因揽收或承运商同步出现延迟；超过合理时间未更新时请提供订单号联系人工客服。演示订单及物流单号均为虚构数据。",
    },
    {
        "title": "签收异常与包裹破损",
        "category": "配送服务",
        "keywords": ["包裹破损", "少件", "错发", "未收到", "签收异常"],
        "content": "发现外包装破损、商品少件或错发时，建议保留外包装、面单和商品照片，并尽快联系人工客服登记；如物流显示签收但本人未收到，可先向家人、门卫或承运方核实。客服核实前不承诺赔付或退款结果。",
    },
    {
        "title": "促销与优惠券使用",
        "category": "优惠活动",
        "keywords": ["优惠券", "折扣", "满减", "促销", "活动价"],
        "content": "当前演示目录没有配置真实优惠券或实时促销活动。商品展示价格为演示标价，不代表任何平台的实时成交价；如页面出现活动，以结算页实际可用优惠为准。客服不会编造优惠码或保证未配置的折扣。",
    },
    {
        "title": "支付与付款状态",
        "category": "订单服务",
        "keywords": ["支付", "付款", "扣款", "支付失败", "重复扣款"],
        "content": "ShopMate 演示项目不接入支付渠道，不会发起扣款或真实付款。演示订单中的金额和状态仅用于功能展示。真实支付失败、重复扣款或到账问题需要由实际销售平台或支付渠道核对。",
    },
    {
        "title": "预售及定制商品说明",
        "category": "商品服务",
        "keywords": ["预售", "定制", "定做", "发货时间", "无理由退货"],
        "content": "当前目录商品均为演示现货记录，没有真实预售或定制下单能力。真实预售商品的预计发货日期、定制范围及售后限制应以商品详情和订单确认页面为准；系统不会根据普通库存记录推断预售安排。",
    },
    {
        "title": "隐私与客服信息保护",
        "category": "账户与隐私",
        "keywords": ["隐私", "个人信息", "手机号", "地址", "订单信息"],
        "content": "查询订单和处理售后时只应提供必要的订单信息。不要在聊天中发送完整银行卡号、支付密码、短信验证码或账户密码。ShopMate 演示账号和订单是本地示例数据；正式接入真实店铺前还需增加身份校验、权限控制和隐私数据脱敏。",
    },
    {
        "title": "包装与礼品服务",
        "category": "配送服务",
        "keywords": ["包装", "礼盒", "礼品", "赠品", "礼物"],
        "content": "当前演示目录未配置礼盒、礼品包装或赠品库存。是否提供礼品服务需以商品详情或人工客服确认结果为准，客服不会承诺未录入的包装选项。",
    },
    {
        "title": "退款审核与到账说明",
        "category": "售后政策",
        "keywords": ["退款审核", "退款到账", "退钱", "模拟退款", "退款成功"],
        "content": "真实店铺的退款申请需要按订单状态和售后规则审核，退款到账时间由实际支付渠道决定。本项目提供的退款工具只会写入本地演示记录并返回“模拟处理成功”，不会连接支付渠道、实际退款或改变真实订单；客服必须明确说明这是模拟结果。",
    },
]

COLOR_CODES = {
    "黑色": "BK", "白色": "WH", "灰色": "GY", "藏青": "NV", "蓝色": "BL",
    "牛仔蓝": "DB", "粉色": "PK", "红色": "RD", "米色": "BE", "卡其": "KH",
    "绿色": "GN", "咖色": "BR",
}
SIZE_CODES = {"XS": "XS", "S": "S", "M": "M", "L": "L", "XL": "XL", "2XL": "2X", "均码": "OS"}


def _make_variants(sku: str, colors: list[str], sizes: list[str], stock: int) -> list[dict]:
    combinations = [(color, size) for color in colors for size in sizes]
    if not combinations:
        return []
    base, remainder = divmod(stock, len(combinations))
    return [
        {
            "sku": f"{sku}-{COLOR_CODES[color]}-{SIZE_CODES[size]}",
            "color": color,
            "size": size,
            "stock": base + (1 if index < remainder else 0),
        }
        for index, (color, size) in enumerate(combinations)
    ]


def _product(
    sku: str,
    name: str,
    category: str,
    description: str,
    price: str,
    stock: int,
    keywords: list[str],
    colors: list[str],
    sizes: list[str],
) -> dict:
    variants = _make_variants(sku, colors, sizes, stock)
    return {
        "sku": sku,
        "name": name,
        "category": category,
        "description": description,
        "price": Decimal(price),
        "stock": sum(variant["stock"] for variant in variants),
        "keywords": keywords,
        "variants": variants,
    }


PRODUCTS = [
    _product("TSH-001", "经典纯棉圆领T恤", "T恤", "日常基础款纯棉圆领短袖，常规版型，适合单穿或内搭。", "79.00", 36, ["T恤", "短袖", "纯棉", "圆领", "上衣"], ["白色", "黑色", "灰色"], ["S", "M", "L", "XL"]),
    _product("SWT-002", "宽松连帽卫衣", "卫衣", "宽松版型连帽卫衣，适合日常休闲穿着。", "199.00", 18, ["卫衣", "连帽", "宽松", "上衣"], ["灰色", "藏青", "米色"], ["S", "M", "L", "XL"]),
    _product("JNS-003", "高腰直筒牛仔裤", "牛仔裤", "高腰直筒版型牛仔长裤，日常通勤与休闲均可搭配。", "169.00", 12, ["牛仔裤", "牛仔", "长裤", "裤子"], ["牛仔蓝", "黑色"], ["S", "M", "L", "XL"]),
    _product("DRS-004", "法式碎花连衣裙", "连衣裙", "法式风格碎花连衣裙，轻盈面料，适合日常与约会场景。", "239.00", 8, ["连衣裙", "碎花裙", "裙子", "法式"], ["米色", "藏青"], ["S", "M", "L", "XL"]),
    _product("SHT-005", "基础款牛津纺衬衫", "衬衫", "简洁通勤风牛津纺长袖衬衫，常规衣领与门襟设计。", "129.00", 0, ["衬衫", "长袖", "通勤", "上衣"], ["白色", "蓝色"], ["S", "M", "L", "XL"]),
    _product("JKT-006", "通勤休闲西装外套", "外套", "适合通勤搭配的休闲西装外套，简洁单排扣设计。", "329.00", 5, ["西装", "外套", "通勤", "夹克"], ["黑色", "卡其"], ["S", "M", "L", "XL"]),
    _product("CAR-007", "软糯针织开衫", "针织衫", "柔软针织开衫，适合春秋叠穿，具体护理方式请查看洗标。", "189.00", 21, ["针织", "开衫", "毛衣"], ["米色", "灰色", "红色"], ["S", "M", "L", "XL"]),
    _product("SUN-008", "轻薄防晒衣", "防晒衣", "轻薄便携的日常防晒外套，连帽设计，适合户外通勤。", "159.00", 16, ["防晒衣", "防晒", "外套", "连帽"], ["白色", "粉色", "藏青"], ["S", "M", "L", "XL"]),
    _product("SKT-009", "高腰百褶半身裙", "半身裙", "高腰百褶设计半身裙，可搭配衬衫、针织衫或T恤。", "119.00", 9, ["半身裙", "百褶裙", "裙子"], ["黑色", "米色", "藏青"], ["S", "M", "L", "XL"]),
    _product("DWN-010", "轻暖短款羽绒服", "羽绒服", "短款轻暖羽绒外套，立领设计，商品参数以详情页为准。", "399.00", 4, ["羽绒服", "冬装", "外套", "保暖"], ["黑色", "米色", "绿色"], ["S", "M", "L", "XL"]),
    _product("PLO-011", "简约翻领短袖Polo衫", "Polo衫", "简约翻领短袖Polo衫，适合日常与轻商务穿搭。", "109.00", 27, ["Polo", "翻领", "短袖", "上衣"], ["白色", "藏青", "绿色"], ["S", "M", "L", "XL"]),
    _product("LSV-012", "基础长袖打底衫", "打底衫", "柔软亲肤长袖打底衫，可单穿或作为内搭。", "89.00", 31, ["打底衫", "长袖", "内搭", "上衣"], ["白色", "黑色", "咖色"], ["S", "M", "L", "XL"]),
    _product("FLN-013", "格纹法兰绒衬衫", "衬衫", "格纹法兰绒长袖衬衫，可单穿或作为外搭。", "149.00", 14, ["格纹", "法兰绒", "衬衫", "外搭"], ["红色", "藏青", "绿色"], ["M", "L", "XL", "2XL"]),
    _product("TRC-014", "中长款风衣外套", "风衣", "中长款通勤风衣，腰带设计，春秋季节日常搭配。", "359.00", 11, ["风衣", "外套", "通勤", "中长款"], ["卡其", "米色", "黑色"], ["S", "M", "L", "XL"]),
    _product("DNM-015", "复古水洗牛仔夹克", "牛仔外套", "复古水洗牛仔夹克，适合春秋季叠穿。", "259.00", 7, ["牛仔夹克", "牛仔外套", "短外套"], ["牛仔蓝", "黑色"], ["M", "L", "XL", "2XL"]),
    _product("WLP-016", "垂感阔腿长裤", "休闲裤", "直筒阔腿版型长裤，适合通勤及日常穿着。", "179.00", 20, ["阔腿裤", "休闲裤", "长裤", "直筒"], ["黑色", "卡其", "灰色"], ["S", "M", "L", "XL"]),
    _product("SHT-017", "轻便休闲短裤", "短裤", "轻便日常休闲短裤，松紧腰设计，具体尺寸以详情页为准。", "99.00", 24, ["短裤", "休闲裤", "夏装"], ["黑色", "米色", "藏青"], ["S", "M", "L", "XL"]),
    _product("LGS-018", "高弹运动紧身裤", "运动裤", "高弹力运动长裤，适合日常运动及休闲穿着。", "139.00", 19, ["运动裤", "紧身裤", "瑜伽裤", "健身"], ["黑色", "灰色", "藏青"], ["S", "M", "L", "XL"]),
    _product("VST-019", "轻量立领羽绒马甲", "马甲", "轻量立领羽绒马甲，适合秋冬叠穿。", "289.00", 6, ["马甲", "羽绒马甲", "背心", "保暖"], ["黑色", "米色", "绿色"], ["M", "L", "XL", "2XL"]),
    _product("SCA-020", "柔软针织围巾", "配饰", "柔软针织围巾，均码设计，颜色以所选规格为准。", "69.00", 33, ["围巾", "针织", "配饰"], ["灰色", "米色", "红色"], ["均码"]),
    _product("CAP-021", "简约刺绣棒球帽", "配饰", "简约刺绣棒球帽，后围可调节，均码设计。", "59.00", 28, ["棒球帽", "帽子", "配饰"], ["黑色", "白色", "藏青"], ["均码"]),
    _product("BEL-022", "经典简约针扣腰带", "配饰", "简约针扣腰带，提供多种长度，请按详情尺寸选择。", "79.00", 15, ["腰带", "皮带", "配饰"], ["黑色", "咖色"], ["S", "M", "L"]),
    _product("SOX-023", "纯棉中筒袜三双装", "袜品", "纯棉中筒袜三双装，均码设计，具体成分以商品标签为准。", "39.00", 42, ["袜子", "中筒袜", "棉袜"], ["白色", "黑色", "灰色"], ["均码"]),
    _product("CAM-024", "细肩带基础吊带", "吊带", "简洁细肩带基础吊带，可作内搭或夏季单穿。", "69.00", 18, ["吊带", "背心", "内搭", "夏装"], ["白色", "黑色", "粉色"], ["S", "M", "L", "XL"]),
]


def initialize_database() -> None:
    upgrade_schema()
    with SessionLocal() as session:
        existing_titles = set(session.scalars(select(KnowledgeEntry.title)).all())
        session.add_all(
            KnowledgeEntry(**item)
            for item in KNOWLEDGE
            if item["title"] not in existing_titles
        )
        now = utcnow()
        demo_orders = [
            DemoOrder(
                id="OD-240801",
                customer_id="demo-customer",
                item_name="经典纯棉圆领T恤",
                status="delivered",
                amount=79.0,
                tracking_number="SF-DEMO-801",
                placed_at=now - timedelta(days=5),
                delivered_at=now - timedelta(days=2),
            ),
            DemoOrder(
                id="OD-240802",
                customer_id="demo-customer",
                item_name="宽松连帽卫衣",
                status="shipped",
                amount=199.0,
                tracking_number="YT-DEMO-802",
                placed_at=now - timedelta(days=1),
            ),
            DemoOrder(
                id="OD-240803",
                customer_id="demo-customer",
                item_name="高腰直筒牛仔裤",
                status="processing",
                amount=169.0,
                tracking_number=None,
                placed_at=now,
            ),
            DemoOrder(
                id="OD-240804",
                customer_id="demo-customer",
                item_name="法式碎花连衣裙",
                status="delivered",
                amount=239.0,
                tracking_number="SF-DEMO-804",
                placed_at=now - timedelta(days=16),
                delivered_at=now - timedelta(days=12),
            ),
        ]
        for order in demo_orders:
            existing_order = session.get(DemoOrder, order.id)
            if not existing_order:
                session.add(order)
            else:
                existing_order.item_name = order.item_name
                existing_order.amount = order.amount

        existing_products = {
            product.sku: product for product in session.scalars(select(DemoProduct)).all()
        }
        for product_data in PRODUCTS:
            product = existing_products.get(product_data["sku"])
            if product is None:
                session.add(DemoProduct(**product_data))
            else:
                for key, value in product_data.items():
                    setattr(product, key, value)
        session.commit()
