# Publishing Checklist

Use this list before pushing `KhaldunianModel` to GitHub.

## Recommended Steps

1. Review the README and replace any wording you want to personalize.
2. Confirm the final open-source license text you want to publish.
3. Add a `LICENSE` file that matches that choice.
4. Decide whether you want to include generated figures in the repository or keep the repo code-only.
5. If the manuscript becomes public, add its DOI, URL, or preprint link to `README.md` and `CITATION.cff`.
6. Check that author name, affiliation, and contact details are exactly how you want them displayed publicly.
7. Run the analysis scripts once in a clean environment to verify dependency completeness.

## Suggested GitHub Metadata

- Repository name: `KhaldunianModel`
- Short description: `System dynamics simulations inspired by Ibn Khaldun's theory of social change`
- Suggested topics: `system-dynamics`, `computational-social-science`, `simulation`, `ode`, `ibn-khaldun`, `policy-analysis`

## Minimal Git Commands

If you want to initialize and push this folder as its own repository:

```bash
git init
git add .
git commit -m "Initial public research code release"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Important Note

The source headers currently mention the GNU General Public License, but they do not yet specify a final license file and version in this folder. Confirm that choice before public release.
