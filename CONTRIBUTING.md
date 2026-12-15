The ML Emulation Layer for Vulkan® project welcomes contributions under the
Apache-2.0 license.

Before we can accept your contribution, you need to certify its origin and give
us your permission. For this process we use the Developer Certificate of Origin
(DCO) V1.1 [https://developercertificate.org](https://developercertificate.org).

To indicate that you agree to the terms of the DCO, you "sign off" your
contribution by adding a line with your name and e-mail address to every git
commit message. You must use your real name, no pseudonyms or anonymous
contributions are accepted. If there are more than one contributor, everyone
adds their name and e-mail to the commit message.

```
Author: John Doe \<john.doe@example.org\>
Date:   Mon Feb 29 12:12:12 2016 +0000

Title of the commit

Short description of the change.

Signed-off-by: John Doe john.doe@example.org
Signed-off-by: Foo Bar foo.bar@example.org
```

The contributions will be code reviewed by Arm® before they can be accepted
into the repository.

## C++ linting

Tests use a focused check set in `tests/.clang-tidy`, inheriting the shared
warning policy and check options.

## Diagram authoring

Documentation uses committed SVG assets. For Mermaid diagrams, keep the `.mmd`
source beside the matching `.svg` file in `docs/source/assets/diagrams/`.
Edit the Mermaid source and regenerate its SVG manually with external rendering
tools, then commit both files together. Review the result at the documentation's
reading width and preserve useful captions, alternative text and prose in the
RST page. SVG diagrams can also be edited directly.

Give each SVG figure an explicit `:width:` option at its intrinsic width, unless
an existing intentional width is needed. Sphinx's default
`html_scaled_image_link = True` makes these figures link to the full-size SVG.

Documentation builds and CI consume the SVGs without generating or checking
rendered diagrams; they need no Mermaid, Node/npm or browser installation.
