# Nano Account Tool

## Overview
Reads the balance of one or more [Nano](https://nano.org) (XNO) accounts from a Nano node's JSON-RPC API, together with the total that has been sent to each account but not yet received by it. An agent can use it to check whether a payment to an account has arrived.

The tool is read-only. It holds no private key, signs nothing and cannot send funds. It asks the node you configure; there is no default node.

- Every address is checked locally (prefix, alphabet and Blake2b checksum) before any request is sent, so a mistyped address fails at once instead of reading as an empty account.
- Amounts come back both in raw (the integer unit, 1 XNO = 10^30 raw) and as exact decimal XNO strings, computed with integers only.
- A malformed node answer (a missing field, a number that is not a decimal string of raw, a value beyond the 128-bit range) is reported as a failure for that account, never read as zero.

## Prerequisites and Dependencies
- Python 3.12 or later
- `atomic-agents`
- `pydantic`
- `aiohttp`
- The JSON-RPC URL of a Nano node: your own node (`http://127.0.0.1:7076` by default) or a public RPC endpoint.

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `nano_account`.
2. Or copy the `tool/` folder directly into your project.

## Configuration
- `node_url` (str): JSON-RPC URL of the Nano node. Falls back to the `NANO_NODE_URL` environment variable when empty. Must be an `http` or `https` URL.
- `timeout` (float): HTTP timeout in seconds (default 15).

## Input & Output Structure

### Input Schema
- `accounts` (list[str]): 1 to 20 Nano addresses (`nano_...`, or the legacy `xrb_...`).

### Output Schema
- `balances`: one `NanoAccountBalance` per account that could be looked up, with `account`, `balance_raw`, `balance_xno`, `receivable_raw` and `receivable_xno`. The balance is the confirmed balance the node reports; the receivable total counts send blocks to the account that it has not received yet.
- `failures`: one `NanoAccountFailure` (`account`, `error`) per account whose lookup failed while others succeeded. If every lookup fails, the tool raises instead.

## Usage

```python
from tool.nano_account import NanoAccountTool, NanoAccountToolConfig, NanoAccountToolInputSchema

tool = NanoAccountTool(config=NanoAccountToolConfig(node_url="http://127.0.0.1:7076"))

output = tool.run(NanoAccountToolInputSchema(
    accounts=["nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"],
))

for item in output.balances:
    print(item.account, item.balance_xno, "XNO, receivable", item.receivable_xno, "XNO")
```

Each account is one `account_balance` RPC call, sent concurrently.

## Testing
The tests run offline against a local stub node:

```bash
uv run pytest tests/
```

## Contributing
PRs welcome. See the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project.
