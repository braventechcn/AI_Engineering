"""生成完全虚构的订单语料；指定 --as-of 即可复现具体订单日期。"""

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "data" / "customer_service" / "orders.json"
)


def generate_orders(as_of: date) -> list[dict]:
    """生成不同归属和履约状态的订单，用于查询、退款、权限和发票测试。"""
    rows = [
        (
            "1234567890",
            "demo-user",
            1,
            "已发货",
            "星桥配送，包裹已到苏州分拨中心",
            12900,
            "桌面阅读灯",
        ),
        (
            "1234567891",
            "demo-user",
            1,
            "待发货",
            "商家备货中，尚未生成运单",
            6800,
            "帆布收纳包",
        ),
        ("1234567892", "demo-user", 3, "已签收", "已由收件人签收", 3990, "记事本"),
        (
            "1234567893",
            "demo-user",
            6,
            "已取消",
            "订单已取消，无物流信息",
            9900,
            "便携支架",
        ),
        (
            "2234567890",
            "other-user",
            1,
            "已发货",
            "星桥配送，包裹运输中",
            8800,
            "保温杯",
        ),
    ]
    return [
        dict(
            order_id=oid,
            user_id=user,
            ordered_on=(as_of - timedelta(days=days)).isoformat(),
            status=status,
            logistics=logistics,
            amount_cents=amount,
            items=[item],
        )
        for oid, user, days, status, logistics, amount, item in rows
    ]


def main():
    """为本地开发或离线验证生成 UTF-8 JSON 文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo("Asia/Shanghai")).date(),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(generate_orders(args.as_of), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
