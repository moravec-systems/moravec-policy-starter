# demo_policy

The template that `python scripts/new_policy.py my_policy` copies. It checks nothing, loads nothing and returns zeros, which on a robot means "go to joint angle zero". Never run it on hardware.

```sh
docker build --platform linux/amd64 -f policy/demo_policy/Dockerfile -t demo-policy:local .
moravec-validate policy/demo_policy --run --image demo-policy:local
```
