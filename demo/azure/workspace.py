"""Inventory and delete an explicitly confirmed Azure resource group."""

from hashlib import sha256
import json


def inventory(setup, data):
    subscription = setup.subscription(data)
    group = setup.name(data, "group")
    scope = ("--subscription", subscription, "--resource-group", group)
    metadata = setup.command("group", "show", *scope)
    resources = sorted(
        ({"id": row["id"], "name": row["name"], "type": row["type"]} for row in
         setup.command("resource", "list", *scope)),
        key=lambda row: row["id"].casefold(),
    )
    workspaces = [row["name"] for row in resources
                  if row["type"].casefold() == "microsoft.machinelearningservices/workspaces"]
    review = dict(subscription=subscription, group=metadata["name"], region=metadata["location"],
                  resources=resources, workspaces=workspaces)
    review["revision"] = sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()
    return review


def delete(setup, data, detach):
    review = inventory(setup, data)
    group = review["group"]
    if data.get("confirmation") != group or data.get("revision") != review["revision"]:
        raise ValueError("Danh sách tài nguyên đã đổi hoặc tên xác nhận chưa khớp. Hãy kiểm tra lại nhóm.")
    scope = ("--subscription", review["subscription"], "--resource-group", group)
    detach(review["subscription"], group)
    for workspace in review["workspaces"]:
        setup.command("ml", "workspace", "delete", *scope, "--name", workspace,
                      "--permanently-delete", "--yes", timeout=900)
    try:
        setup.command("group", "delete", "--subscription", review["subscription"],
                      "--name", group, "--yes", timeout=900)
        exists = setup.command("group", "exists", "--subscription", review["subscription"], "--name", group)
    except RuntimeError as exc:
        raise ValueError("Chưa xác nhận xóa Resource Group. Kiểm tra khóa tài nguyên và kiểm tra lại danh sách nhóm.") from exc
    if exists is not False:
        raise ValueError("Azure vẫn thấy Resource Group. Hãy kiểm tra trạng thái xóa trong Azure.")
    return {"group": group}
