# Release checklist

1. Check that the model repositories and their release branches are available on GitHub. Verify Git LFS assets where applicable.
2. Follow the [index instructions](../utils/tools/README.md) to regenerate and validate both root READMEs and the [catalog](./catalog/).
3. Run `bash init_env.sh nx-3 --check` and `bash init_env.sh nx-5 --check` from the repository root. Test installation and the quick start separately on each target.
4. Review [VERSION](../VERSION), [CHANGELOG.md](../CHANGELOG.md) and the applicable license terms for the release.
