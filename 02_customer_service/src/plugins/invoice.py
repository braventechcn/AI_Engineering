"""内置电子发票插件模板。启用时将文件名写入 runtime.json。"""


def issue_invoice(order: dict, title: str) -> dict:
    """根据已核对的订单生成票面数据，持久化与重复提交由订单服务负责。"""
    if not title.strip():
        raise ValueError("请提供发票抬头")
    return {
        "title": title.strip(),
        "amount_cents": order["amount_cents"],
        "order_id": order["order_id"],
        "kind": "电子普通发票",
    }
