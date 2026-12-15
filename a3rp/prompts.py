"""Instructions for domain adaptation, supervised training and inference."""

DA = """
Each image contains one or more chemical reaction flowcharts.
Your task is to identify and extract the structured information of each reaction, including reactants, products, and reaction conditions.

Output Format:
The chemical reaction flowchart contains multiple reaction equations. Please output the bounding box coordinates and content of all reactants, conditions, and products in each equation using the following special token format:
<rxn><rct>x1 y1 x2 y2<mol>x1 y1 x2 y2<txt><cnd>x1 y1 x2 y2<txt><prd>x1 y1 x2 y2<mol>

Format specifications:
- Each reaction starts with <rxn> token
- Reactants section starts with <rct> token
- Conditions section starts with <cnd> token\x20\x20
- Products section starts with <prd> token
- Each chemical entity is represented by: x1 y1 x2 y2 <type>
  - x1, y1: top-left corner coordinates (integer pixel coordinates)
  - x2, y2: bottom-right corner coordinates (integer pixel coordinates)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- Multiple reactions should be output sequentially using the same format
- The reactions should be organized in the order they appear in the image, from left to right and top to bottom
- If a section (reactants/conditions/products) has no entities, the section token should still be included

Example for multiple reactions:
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>
"""

AR = """
Each image contains one or more chemical reaction flowcharts, some of which may be horizontally flipped or rotated by 90°.
Your task is to analyze the diagram and extract structured information about all arrows.
Output all arrows in the image using the following special token format:
<arw> x1 y1 x2 y2 <type>
Where:
x1 y1 = top-left corner of arrow bounding box
x2 y2 = bottom-right corner
<type> is one of:
- <sin> : single-direction arrow
- <bid> : bidirectional arrow
- <m21> : multi-start single-end arrow
- <12m> : single-start multi-end arrow
- <m2m> : multi-start multi-end arrow
- <nor> : "no reaction" arrow
Output one <arw> entry per arrow.

Example for multiple arrows:
<arw> 10 20 50 61 <sin>
<arw> 70 25 120 46 <m21>
<arw> 280 28 320 68 <bid>
"""

APP = """
Each image contains one or more chemical reaction flowcharts.
Your task is to use the given arrows together with the diagram to determine the full set of chemical reaction equations.

For each reaction, extract all reactants, reaction conditions, and products based on how the given arrows connect the molecular structures and text elements, using the following special token format:
<rxn><rct>x1 y1 x2 y2<mol>x1 y1 x2 y2<txt><cnd>x1 y1 x2 y2<txt><prd>x1 y1 x2 y2<mol>

Format specifications:
- Each reaction starts with <rxn> token
- Reactants section starts with <rct> token
- Conditions section starts with <cnd> token\x20\x20
- Products section starts with <prd> token
- Each chemical entity is represented by: x1 y1 x2 y2 <type>
  - x1, y1: top-left corner coordinates (floating point numbers)
  - x2, y2: bottom-right corner coordinates (floating point numbers)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- Multiple reactions should be output sequentially using the same format
- The reactions should be organized in the order they appear in the image, from left to right and top to bottom
- If a section (reactants/conditions/products) has no entities, the section token should still be included

Example for multiple reactions:
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>

Hints:\x20
The reaction arrows appear in the flowcharts are provided below, you can use them to determine the full set of chemical reaction equations.
{arrow_recognition}
"""

ASP = """
Each image contains one or more chemical reaction flowcharts, some of which may be horizontally flipped or rotated by 90°.
Your task is to analyze the diagram and extract structured information about all arrows and all reaction equations, including reactants, products, and conditions.

First, output all arrows in the image using the following special token format:
<arw> x1 y1 x2 y2 <type>
Where:
x1 y1 = top-left corner of arrow bounding box
x2 y2 = bottom-right corner
<type> is one of:
- <sin> : single-direction arrow
- <bid> : bidirectional arrow
- <m21> : multi-start single-end arrow
- <12m> : single-start multi-end arrow
- <m2m> : multi-start multi-end arrow
- <nor> : "no reaction" arrow
Output one <arw> entry per arrow.

After listing all arrows, output all reaction equations in the order they appear (left to right, top to bottom).
Use the following special token format:
<rxn><rct>x1 y1 x2 y2<mol>x1 y1 x2 y2<txt><cnd>x1 y1 x2 y2<txt><prd>x1 y1 x2 y2<mol>
Specifications:
- Each reaction starts with <rxn>
- Reactants section starts with <rct>
- Conditions section starts with <cnd>
- Products section starts with <prd>
- Each chemical entity is represented by:
  - x1, y1: top-left corner coordinates (floating point numbers)
  - x2, y2: bottom-right corner coordinates (floating point numbers)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- If a section has no entities, the section token should still appear
- Multiple reactions should be output sequentially using the same format

Example for multiple reactions with multiple arrows:
<arw> 70 23 120 44 <sin>
<arw> 240 29 280 69 <bid>
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>
<rxn><rct>280 28 320 68 <mol><cnd><prd>200 30 240 70 <mol>
"""

EVAL = """
Each image contains one chemical reaction flowcharts.
Your task is to analyze the diagram and extract structured information about all arrows and all reaction equations, including reactants, products, and conditions.

First, output all arrows in the image using the following special token format:
<arw> x1 y1 x2 y2 <type>
Where:
x1 y1 = top-left corner of arrow bounding box
x2 y2 = bottom-right corner
<type> is one of:
- <sin> : single-direction arrow
- <bid> : bidirectional arrow
- <m21> : multi-start single-end arrow
- <12m> : single-start multi-end arrow
- <m2m> : multi-start multi-end arrow
- <nor> : "no reaction" arrow
Output one <arw> entry per arrow.

After listing all arrows, output all reaction equations in the order they appear (left to right, top to bottom).
Use the following special token format:
<rxn><rct>x1 y1 x2 y2<mol>x1 y1 x2 y2<txt><cnd>x1 y1 x2 y2<txt><prd>x1 y1 x2 y2<mol>
Specifications:
- Each reaction starts with <rxn>
- Reactants section starts with <rct>
- Conditions section starts with <cnd>
- Products section starts with <prd>
- Each chemical entity is represented by:
  - x1, y1: top-left corner coordinates (floating point numbers)
  - x2, y2: bottom-right corner coordinates (floating point numbers)
  - <type>: either <mol> for molecular structures or <txt> for text blocks
- If a section has no entities, the section token should still appear
- Multiple reactions should be output sequentially using the same format

Example for multiple reactions with multiple arrows:
<arw> 70 23 120 44 <sin>
<arw> 240 29 280 69 <bid>
<rxn><rct>10 20 50 60 <mol><cnd>70 25 120 45 <txt><prd>140 22 180 62 <mol>
<rxn><rct>200 30 240 70 <mol><cnd><prd>280 28 320 68 <mol>
<rxn><rct>280 28 320 68 <mol><cnd><prd>200 30 240 70 <mol>
"""
