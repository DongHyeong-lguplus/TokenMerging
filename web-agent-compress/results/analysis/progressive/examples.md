# 층별 점진 제거 예시 (쿼리와 함께 보기)

각 예시: 과제·이전 액션(쿼리) → 단계별로 남은 이미지 칸(그림, 밝은 칸이 남은 토큰, 노란 테두리 = 정답 element) → 단계별로 남은 DOM 줄(줄 토큰 중 남은 비율). 표시: ★ 정답 element 줄, R 스크린샷과 중복 판정, P 보호 줄

## image: carmax (`62c8edb4-1cad-440c-98da-98c1127a4c4b`)

- **과제(query)**: see Nissan and Honda cars for sale near Kentwood, MI 49512
- **이전 액션**: [link]  SEARCH CARS -> CLICK / [heading]  Distance & Shipping -> CLICK / [button]  Change Location -> CLICK / [textbox]  Enter ZIP or State -> TYPE: 49512 / [button]  Set My Store -> CLICK / [button]  set store -> CLICK / [button]  Make -> CLICK
- **정답**: CLICK → 기준 출력 `ELEMENT: I
ACTION: CLICK
VALUE:`

### prog_pdrop_tail_joint → 출력 `ELEMENT: I
ACTION: CLICK
VALUE:` (정답)

![image_prog_pdrop_tail_joint.png](image_prog_pdrop_tail_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [111821] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111821] <input value="on" type="checkbox"> |
| P [114177] <button type="button">  | 100% | 100% | 100% | [114177] <button type="button"> |
| P [114181] <button type="button">  | 100% | 100% | 100% | [114181] <button type="button"> |
| P [114744] <button title="Get Your Offer" type="button"> Get Your Offer | 100% | 100% | 100% | [114744] <button title="Get Your Offer" type="button"> Get Your Offer |
| P [114751] <button type="button">  | 100% | 100% | 100% | [114751] <button type="button"> |
| P [114975] <button type="button">  | 100% | 100% | 100% | [114975] <button type="button"> |
| P [115013] <button type="button">  | 100% | 100% | 100% | [115013] <button type="button"> |
| P [115245] <button type="button">  | 100% | 100% | 100% | [115245] <button type="button"> |
| P [115283] <button type="button">  | 100% | 100% | 100% | [115283] <button type="button"> |
| P [115505] <a> Visit Research | 100% | 100% | 100% | [115505] <a> Visit Research |
|  [111816] <li role="presentation"> Kia (2,031) | 100% | 100% | 91% | [111816] <li role="presentation"> Kia (2,…1) |
| R [111832] <li role="presentation"> Land Rover (365) | 86% | 76% | 76% | [111832] <li…presentation"> Land Rover (…) |
| ★P [110734] <li role="presentation"> Nissan (2,794) | 38% | 38% | 38% | [110734] <li role="presentation"> Nissan…4) |
| ★P [111948] <input value="on" type="checkbox">  | 0% | 0% | 0% | [111948] <input value="on" type="checkbox">… |
| (그 외 341줄 생략) |  |  |  | |

### prog_early_tail_joint → 출력 `ELEMENT: I
ACTION: CLICK
VALUE:` (정답)

![image_prog_early_tail_joint.png](image_prog_early_tail_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [111821] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111821] <input value="on" type="checkbox"> |
| P [111837] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111837] <input value="on" type="checkbox"> |
| P [114177] <button type="button">  | 100% | 100% | 100% | [114177] <button type="button"> |
| P [114181] <button type="button">  | 100% | 100% | 100% | [114181] <button type="button"> |
| P [114426] <button type="button">  | 100% | 100% | 100% | [114426] <button type="button"> |
| P [114460] <button type="button">  | 100% | 100% | 100% | [114460] <button type="button"> |
| P [114744] <button title="Get Your Offer" type="button"> Get Your Offer | 100% | 100% | 100% | [114744] <button title="Get Your Offer" type="button"> Get Your Offer |
| P [114751] <button type="button">  | 100% | 100% | 100% | [114751] <button type="button"> |
| P [114755] <button type="button">  | 100% | 100% | 100% | [114755] <button type="button"> |
| P [115505] <a> Visit Research | 100% | 100% | 100% | [115505] <a> Visit Research |
| P [114432] <a> 2020 Buick Enclave Essence | 100% | 91% | 91% | [114432] <a> 2020 Buick…clave Essence |
| R [115502] <div> Explore customer reviews, pros & cons, reliability ratings and more | 100% | 100% | 83% | [115…2] <div> Explore customer reviews, pros &…, reliability… and more |
| ★P [110734] <li role="presentation"> Nissan (2,794) | 50% | 12% | 12% | [110734] <li role="presentation"> Nissan… |
| ★P [111948] <input value="on" type="checkbox">  | 100% | 0% | 0% | [111948] <input value="on" type="checkbox">… |
| (그 외 341줄 생략) |  |  |  | |

### prog_pdrop_last_joint → 출력 `ELEMENT: I
ACTION: CLICK
VALUE:` (정답)

![image_prog_pdrop_last_joint.png](image_prog_pdrop_last_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [111821] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111821] <input value="on" type="checkbox"> |
| P [111837] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111837] <input value="on" type="checkbox"> |
| P [114177] <button type="button">  | 100% | 100% | 100% | [114177] <button type="button"> |
| P [114181] <button type="button">  | 100% | 100% | 100% | [114181] <button type="button"> |
| P [114426] <button type="button">  | 100% | 100% | 100% | [114426] <button type="button"> |
| P [114460] <button type="button">  | 100% | 100% | 100% | [114460] <button type="button"> |
| P [114700] <button type="button">  | 100% | 100% | 100% | [114700] <button type="button"> |
| P [114751] <button type="button">  | 100% | 100% | 100% | [114751] <button type="button"> |
| P [114755] <button type="button">  | 100% | 100% | 100% | [114755] <button type="button"> |
| P [114975] <button type="button">  | 100% | 100% | 100% | [114975] <button type="button"> |
| P [115005] <button type="button">  | 100% | 100% | 100% | [115005] <button type="button"> |
| P [115013] <button type="button">  | 100% | 100% | 100% | [115013] <button type="button"> |
| ★P [110734] <li role="presentation"> Nissan (2,794) | 38% | 38% | 38% | [110734] <li role="presentation"> Nissan…4) |
| ★P [111948] <input value="on" type="checkbox">  | 0% | 0% | 0% | [111948] <input value="on" type="checkbox">… |
| (그 외 341줄 생략) |  |  |  | |

### prog_early_last_joint → 출력 `ELEMENT: I
ACTION: CLICK
VALUE:` (정답)

![image_prog_early_last_joint.png](image_prog_early_last_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [111821] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111821] <input value="on" type="checkbox"> |
| P [111837] <input value="on" type="checkbox">  | 100% | 100% | 100% | [111837] <input value="on" type="checkbox"> |
| P [114177] <button type="button">  | 100% | 100% | 100% | [114177] <button type="button"> |
| P [114181] <button type="button">  | 100% | 100% | 100% | [114181] <button type="button"> |
| P [114426] <button type="button">  | 100% | 100% | 100% | [114426] <button type="button"> |
| P [114460] <button type="button">  | 100% | 100% | 100% | [114460] <button type="button"> |
| P [114464] <button type="button">  | 100% | 100% | 100% | [114464] <button type="button"> |
| P [114700] <button type="button">  | 100% | 100% | 100% | [114700] <button type="button"> |
| P [114744] <button title="Get Your Offer" type="button"> Get Your Offer | 100% | 100% | 100% | [114744] <button title="Get Your Offer" type="button"> Get Your Offer |
| P [114751] <button type="button">  | 100% | 100% | 100% | [114751] <button type="button"> |
| P [114755] <button type="button">  | 100% | 100% | 100% | [114755] <button type="button"> |
| P [114759] <button type="button">  | 100% | 100% | 100% | [114759] <button type="button"> |
| ★P [111948] <input value="on" type="checkbox">  | 100% | 0% | 0% | [111948] <input value="on" type="checkbox">… |
| ★P [110734] <li role="presentation"> Nissan (2,794) | 38% | 0% | 0% | [110734] <li role="presentation">… |
| (그 외 341줄 생략) |  |  |  | |

## table: discogs (`cd89489e-4f63-42cc-bd85-967c86bca4f2`)

- **과제(query)**: Find the name of Depeche mode's latest album and add it to my wantlist.
- **이전 액션**: [button]  Explore -> CLICK / [link]  Electronic -> CLICK / [img]  Depeche Mode -> CLICK / [combobox]  Sort -> SELECT: Year, 9-0
- **정답**: CLICK → 기준 출력 `ELEMENT: AG
ACTION: CLICK
VALUE:`

### prog_pdrop_tail_joint → 출력 `ELEMENT: AG
ACTION: CLICK
VALUE:` (정답)

![table_prog_pdrop_tail_joint.png](table_prog_pdrop_tail_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
|  [23431] <div> Sites: | 100% | 100% | 100% | [23431] <div> Sites: |
| P [23705] <input placeholder="Search" type="text">  | 100% | 100% | 100% | [23705] <input placeholder="Search" type="text"> |
| P [24411] <button>  | 100% | 100% | 100% | [24411] <button> |
| R [23517] <span> Viewing All | 100% | 77% | 54% | […7…span> Viewing All |
| P [23438] <a> Facebook | 100% | 100% | 50% | [23438] <a> Facebook… |
| P [24214] <a> Next | 100% | 100% | 50% | [24214] <a> Next… |
| P [24241] <label> Sort | 100% | 100% | 50% | [24241] <label> Sort… |
| P [24294] <th> Title | 100% | 100% | 50% | [24294] <th> Title… |
| P [25024] <a> Spirit | 100% | 50% | 50% | [25024] <a>… |
| ★P [22626] <a> Memento Mori | 75% | 75% | 50% | [22626] <a> Memento… |
| R [33355] <h2> Let's manage your privacy | 100% | 100% | 41% | [3…> Let… your privacy |
| P [24262] <label> Show items per page | 100% | 40% | 40% | [24262] <label> Show items… |
| (그 외 163줄 생략) |  |  |  | |

### prog_early_tail_joint → 출력 `ELEMENT: AG
ACTION: CLICK
VALUE:` (정답)

![table_prog_early_tail_joint.png](table_prog_early_tail_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [23438] <a> Facebook | 100% | 100% | 100% | [23438] <a> Facebook |
| P [23456] <a> Wikipedia | 100% | 100% | 100% | [23456] <a> Wikipedia |
| P [23705] <input placeholder="Search" type="text">  | 100% | 100% | 100% | [23705] <input placeholder="Search" type="text"> |
| P [23707] <button title="Search" type="submit">  | 100% | 100% | 100% | [23707] <button title="Search" type="submit"> |
| P [24214] <a> Next | 100% | 100% | 100% | [24214] <a> Next |
| P [24241] <label> Sort | 100% | 100% | 100% | [24241] <label> Sort |
| P [24411] <button>  | 100% | 100% | 100% | [24411] <button> |
| P [24597] <button>  | 100% | 100% | 100% | [24597] <button> |
| R [33355] <h2> Let's manage your privacy | 100% | 100% | 94% | [33…55] <h2> Let's manage your privacy |
| R [24206] <span> Prev | 100% | 92% | 92% | [2…206] <span> Prev |
|  [23431] <div> Sites: | 83% | 83% | 83% | [234…] <div> Sites: |
| P [24541] <button> 3 versions | 75% | 75% | 75% | [24541] <button> … versions |
| ★P [22626] <a> Memento Mori | 75% | 25% | 25% | [22626] <a>… |
| (그 외 163줄 생략) |  |  |  | |

### prog_pdrop_last_joint → 출력 `ELEMENT: AG
ACTION: CLICK
VALUE:` (정답)

![table_prog_pdrop_last_joint.png](table_prog_pdrop_last_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
|  [23431] <div> Sites: | 100% | 100% | 100% | [23431] <div> Sites: |
| P [23705] <input placeholder="Search" type="text">  | 100% | 100% | 100% | [23705] <input placeholder="Search" type="text"> |
| P [23707] <button title="Search" type="submit">  | 100% | 100% | 100% | [23707] <button title="Search" type="submit"> |
| P [24214] <a> Next | 100% | 100% | 100% | [24214] <a> Next |
| P [24411] <button>  | 100% | 100% | 100% | [24411] <button> |
| P [23720] <a> 301 Releases | 100% | 100% | 67% | [23720] <a>…301 Releases… |
| R [23684] <li> Discography | 85% | 85% | 62% | […84… <li… Discography |
| R [33355] <h2> Let's manage your privacy | 100% | 94% | 59% | [33…5… <h2> Let… |
| R [23517] <span> Viewing All | 100% | 69% | 54% | […3…7…span> Viewing… |
| R [24206] <span> Prev | 100% | 100% | 50% | [2420…span… |
| P [24241] <label> Sort | 100% | 100% | 50% | [24241] <label> Sort… |
| R [24197] <strong> 1 25 of 301 | 90% | 71% | 48% | …4…7] <strong>…1…5 of… |
| ★P [22626] <a> Memento Mori | 25% | 0% | 0% | [22626] <a>… |
| (그 외 163줄 생략) |  |  |  | |

### prog_early_last_joint → 출력 `ELEMENT: AG
ACTION: CLICK
VALUE:` (정답)

![table_prog_early_last_joint.png](table_prog_early_last_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [23438] <a> Facebook | 100% | 100% | 100% | [23438] <a> Facebook |
| P [23705] <input placeholder="Search" type="text">  | 100% | 100% | 100% | [23705] <input placeholder="Search" type="text"> |
| P [23707] <button title="Search" type="submit">  | 100% | 100% | 100% | [23707] <button title="Search" type="submit"> |
| P [24214] <a> Next | 100% | 100% | 100% | [24214] <a> Next |
| P [24241] <label> Sort | 100% | 100% | 100% | [24241] <label> Sort |
| P [24411] <button>  | 100% | 100% | 100% | [24411] <button> |
| P [24597] <button>  | 100% | 100% | 100% | [24597] <button> |
| P [24761] <button>  | 100% | 100% | 100% | [24761] <button> |
| P [24922] <button>  | 100% | 100% | 100% | [24922] <button> |
| P [25089] <button>  | 100% | 100% | 100% | [25089] <button> |
| R [24206] <span> Prev | 92% | 92% | 92% | [242…6] <span> Prev |
| R [23517] <span> Viewing All | 100% | 92% | 85% | [2…517… <span> Viewing All |
| ★P [22626] <a> Memento Mori | 75% | 25% | 0% | [22626] <a>… |
| (그 외 163줄 생략) |  |  |  | |

## form: kbb (`5fc06638-97a0-43a1-944a-cef0c583b28d`)

- **과제(query)**: Browse used Mercedes cars made between 2004 to 2012 and sort by highest price
- **이전 액션**: [link]  Price New/Used -> CLICK / [div]  Mercedes-Benz -> CLICK
- **정답**: SELECT 2004 → 기준 출력 `ELEMENT: X
ACTION: SELECT
VALUE: 2004`

### prog_pdrop_tail_joint → 출력 `ELEMENT: X
ACTION: SELECT
VALUE: 2012` (오답)

![form_prog_pdrop_tail_joint.png](form_prog_pdrop_tail_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [12210] <button> Price Range | 100% | 100% | 100% | [12210] <button> Price Range |
| P [12220] <button> Condition | 100% | 100% | 100% | [12220] <button> Condition |
| P [12226] <button> Model Years | 100% | 100% | 100% | [12226] <button> Model Years |
| R [12215] <span> to | 100% | 100% | 92% | […2215] <span> to |
| P [13425] <button> Features Clear | 100% | 100% | 67% | [13425] <button> Features Clear… |
| R [12231] <span> to | 100% | 67% | 58% | [1…2…]…span… to |
| P [12222] <label value="used"> Used | 50% | 50% | 50% | [12222] <label value="used">… |
| P [13113] <label role="presentation"> Min price | 100% | 33% | 33% | [13113] <label role="presentation">… |
| P [14459] <a> See Details | 67% | 67% | 33% | [14459] <a>… |
| P [12235] <button> Fuel Economy (MPG Combined) | 71% | 57% | 29% | [12235] <button> Fuel Economy… |
| P [13082] <select placeholder="Min price"> Min price $0 $5,000 $10,000 $15,000 $20,000 $25,000 $30,000 $35,000 $ | 45% | 23% | 22% | [13082] <select placeholder="Min price"> Min… $0 $5…0… $…00…0…00…0…0…0…0…0…0…0…0… |
| P [12267] <a type="regular"> See cars for sale | 100% | 80% | 20% | [12267] <a type="regular">… cars… |
| ★P [12133] <select> 1992 1993 1994 1995 1996 1997 1998 1999 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 201 | 26% | 20% | 18% | [12133] <select> 19…2 1…1…1…1…1…1…1…2…2…2…2…2…2…2…2…2…2…2…2…2… … |
| (그 외 85줄 생략) |  |  |  | |

### prog_early_tail_joint → 출력 `ELEMENT: X
ACTION: SELECT
VALUE: 2004` (정답)

![form_prog_early_tail_joint.png](form_prog_early_tail_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [12210] <button> Price Range | 100% | 100% | 100% | [12210] <button> Price Range |
| R [12215] <span> to | 100% | 100% | 100% | [12215] <span> to |
| P [12220] <button> Condition | 100% | 100% | 100% | [12220] <button> Condition |
| P [13181] <input value="on" type="checkbox">  | 100% | 100% | 100% | [13181] <input value="on" type="checkbox"> |
| P [12226] <button> Model Years | 100% | 100% | 100% | [12226] <button> Model Years |
| P [13383] <label> Any | 100% | 100% | 100% | [13383] <label> Any |
| P [13425] <button> Features Clear | 100% | 100% | 100% | [13425] <button> Features Clear |
| P [14337] <a type="unstyledAll"> Sedan | 100% | 100% | 100% | [14337] <a type="unstyledAll"> Sedan |
| P [12247] <label> Compare | 100% | 100% | 100% | [12247] <label> Compare |
| P [12251] <a type="regular"> See cars for sale | 100% | 100% | 100% | [12251] <a type="regular"> See cars for sale |
| P [14396] <a> See Details | 100% | 100% | 100% | [14396] <a> See Details |
| P [12263] <label> Compare | 100% | 100% | 100% | [12263] <label> Compare |
| ★P [12133] <select> 1992 1993 1994 1995 1996 1997 1998 1999 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 201 | 31% | 8% | 5% | [12133] <select>…19… 1…1…1… … |
| (그 외 85줄 생략) |  |  |  | |

### prog_pdrop_last_joint → 출력 `ELEMENT: X
ACTION: SELECT
VALUE: 2004` (정답)

![form_prog_pdrop_last_joint.png](form_prog_pdrop_last_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [12210] <button> Price Range | 100% | 100% | 100% | [12210] <button> Price Range |
| R [12215] <span> to | 100% | 100% | 100% | [12215] <span> to |
| P [12220] <button> Condition | 100% | 100% | 100% | [12220] <button> Condition |
| P [13181] <input value="on" type="checkbox">  | 100% | 100% | 100% | [13181] <input value="on" type="checkbox"> |
| P [13189] <input value="on" type="checkbox">  | 100% | 100% | 100% | [13189] <input value="on" type="checkbox"> |
| P [12226] <button> Model Years | 100% | 100% | 100% | [12226] <button> Model Years |
| P [13425] <button> Features Clear | 100% | 100% | 100% | [13425] <button> Features Clear |
| R [12231] <span> to | 100% | 100% | 83% | [12231]…span… to |
| P [13113] <label role="presentation"> Min price | 100% | 67% | 67% | [13113] <label role="presentation"> Min… |
| P [14396] <a> See Details | 100% | 100% | 67% | [14396] <a>… Details |
| P [12217] <label role="presentation"> Max price | 67% | 67% | 67% | [12217] <label role="presentation"> Max… |
| P [12222] <label value="used"> Used | 100% | 50% | 50% | [12222] <label value="used">… |
| ★P [12133] <select> 1992 1993 1994 1995 1996 1997 1998 1999 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 201 | 42% | 20% | 14% | [12133] <select> 1…2…1…1…1…1…2…2…2…2…2…2…2…2…2…2…2…2… … |
| (그 외 85줄 생략) |  |  |  | |

### prog_early_last_joint → 출력 `ELEMENT: Y
ACTION: CLICK
VALUE:` (오답)

![form_prog_early_last_joint.png](form_prog_early_last_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [12210] <button> Price Range | 100% | 100% | 100% | [12210] <button> Price Range |
| R [12215] <span> to | 100% | 100% | 100% | [12215] <span> to |
| P [12220] <button> Condition | 100% | 100% | 100% | [12220] <button> Condition |
| P [13181] <input value="on" type="checkbox">  | 100% | 100% | 100% | [13181] <input value="on" type="checkbox"> |
| P [13189] <input value="on" type="checkbox">  | 100% | 100% | 100% | [13189] <input value="on" type="checkbox"> |
| P [12226] <button> Model Years | 100% | 100% | 100% | [12226] <button> Model Years |
| R [12231] <span> to | 100% | 100% | 100% | [12231] <span> to |
| P [13383] <label> Any | 100% | 100% | 100% | [13383] <label> Any |
| P [13384] <input type="radio">  | 100% | 100% | 100% | [13384] <input type="radio"> |
| P [13394] <input type="radio">  | 100% | 100% | 100% | [13394] <input type="radio"> |
| P [13403] <input type="radio">  | 100% | 100% | 100% | [13403] <input type="radio"> |
| P [13414] <input type="radio">  | 100% | 100% | 100% | [13414] <input type="radio"> |
| ★P [12133] <select> 1992 1993 1994 1995 1996 1997 1998 1999 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 201 | 33% | 9% | 5% | [12133] <select> … …3…1…1… … |
| (그 외 85줄 생략) |  |  |  | |

## body: rei (`f50e69a5-f4f9-4c1f-956b-b79f156c1a6d`)

- **과제(query)**: Sign up for a REI Co-Op membership.
- **이전 액션**: 없음
- **정답**: CLICK → 기준 출력 `ELEMENT: S
ACTION: CLICK
VALUE:`

### prog_pdrop_tail_joint → 출력 `ELEMENT: S
ACTION: CLICK
VALUE:` (정답)

![body_prog_pdrop_tail_joint.png](body_prog_pdrop_tail_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [105] <a> Shop REI | 100% | 100% | 100% | [105] <a> Shop REI |
| ★P [108] <a> Membership | 100% | 100% | 100% | [108] <a> Membership |
| P [120] <a> Shop | 100% | 100% | 100% | [120] <a> Shop |
| P [580] <div role="combobox"> Clear Search | 100% | 100% | 100% | [580] <div role="combobox"> Clear Search |
| P [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t | 100% | 100% | 100% | [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t |
| P [122] <button title="search button" type="submit"> Search | 100% | 100% | 100% | [122] <button title="search button" type="submit"> Search |
| P [649] <a> Sign In | 100% | 100% | 100% | [649] <a> Sign In |
| P [130] <a> Cart | 100% | 100% | 100% | [130] <a> Cart |
| P [2393] <button type="button"> Cycle | 100% | 100% | 100% | [2393] <button type="button"> Cycle |
| P [3892] <button type="button"> Run | 100% | 100% | 100% | [3892] <button type="button"> Run |
| P [6370] <button type="button"> Men | 100% | 100% | 100% | [6370] <button type="button"> Men |
| P [7254] <button type="button"> Women | 100% | 100% | 100% | [7254] <button type="button"> Women |
| (그 외 804줄 생략) |  |  |  | |

### prog_early_tail_joint → 출력 `ELEMENT: S
ACTION: CLICK
VALUE:` (정답)

![body_prog_early_tail_joint.png](body_prog_early_tail_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t | 100% | 100% | 100% | [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t |
| P [2393] <button type="button"> Cycle | 100% | 100% | 100% | [2393] <button type="button"> Cycle |
| P [5004] <a> Womens Deals | 100% | 100% | 100% | [5004] <a> Womens Deals |
| P [6127] <a> Womens | 100% | 100% | 100% | [6127] <a> Womens |
| P [7254] <button type="button"> Women | 100% | 100% | 100% | [7254] <button type="button"> Women |
| P [7268] <a> Explore Women | 100% | 100% | 100% | [7268] <a> Explore Women |
| P [8241] <button type="button"> Kids | 100% | 100% | 100% | [8241] <button type="button"> Kids |
| P [8255] <a> Explore Kids | 100% | 100% | 100% | [8255] <a> Explore Kids |
| P [8956] <a> Boys Deals | 100% | 100% | 100% | [8956] <a> Boys Deals |
| P [9031] <button type="button"> Deals | 100% | 100% | 100% | [9031] <button type="button"> Deals |
| P [9045] <a> Explore Deals | 100% | 100% | 100% | [9045] <a> Explore Deals |
| P [9433] <a> More Deals | 100% | 100% | 100% | [9433] <a> More Deals |
| ★P [108] <a> Membership | 50% | 50% | 50% | [108] <a>… |
| (그 외 804줄 생략) |  |  |  | |

### prog_pdrop_last_joint → 출력 `ELEMENT: S
ACTION: CLICK
VALUE:` (정답)

![body_prog_pdrop_last_joint.png](body_prog_pdrop_last_joint.png)

| DOM 줄 | L9 | L18 | L27 | L27에서 남은 토큰 |
|---|---|---|---|---|
| P [105] <a> Shop REI | 100% | 100% | 100% | [105] <a> Shop REI |
| ★P [108] <a> Membership | 100% | 100% | 100% | [108] <a> Membership |
| P [120] <a> Shop | 100% | 100% | 100% | [120] <a> Shop |
| P [580] <div role="combobox"> Clear Search | 100% | 100% | 100% | [580] <div role="combobox"> Clear Search |
| P [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t | 100% | 100% | 100% | [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t |
| P [130] <a> Cart | 100% | 100% | 100% | [130] <a> Cart |
| P [2393] <button type="button"> Cycle | 100% | 100% | 100% | [2393] <button type="button"> Cycle |
| P [6370] <button type="button"> Men | 100% | 100% | 100% | [6370] <button type="button"> Men |
| P [7254] <button type="button"> Women | 100% | 100% | 100% | [7254] <button type="button"> Women |
| P [8241] <button type="button"> Kids | 100% | 100% | 100% | [8241] <button type="button"> Kids |
| P [9031] <button type="button"> Deals | 100% | 100% | 100% | [9031] <button type="button"> Deals |
| P [9586] <button type="button"> Brands | 100% | 100% | 100% | [9586] <button type="button"> Brands |
| (그 외 804줄 생략) |  |  |  | |

### prog_early_last_joint → 출력 `ELEMENT: S
ACTION: CLICK
VALUE:` (정답)

![body_prog_early_last_joint.png](body_prog_early_last_joint.png)

| DOM 줄 | L2 | L9 | L18 | L18에서 남은 토큰 |
|---|---|---|---|---|
| P [580] <div role="combobox"> Clear Search | 100% | 100% | 100% | [580] <div role="combobox"> Clear Search |
| P [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t | 100% | 100% | 100% | [68] <input role="searchbox" placeholder="Search for great gear & clothing" title="search input field" type="t |
| P [2393] <button type="button"> Cycle | 100% | 100% | 100% | [2393] <button type="button"> Cycle |
| P [6127] <a> Womens | 100% | 100% | 100% | [6127] <a> Womens |
| P [6370] <button type="button"> Men | 100% | 100% | 100% | [6370] <button type="button"> Men |
| P [7254] <button type="button"> Women | 100% | 100% | 100% | [7254] <button type="button"> Women |
| P [7268] <a> Explore Women | 100% | 100% | 100% | [7268] <a> Explore Women |
| P [9031] <button type="button"> Deals | 100% | 100% | 100% | [9031] <button type="button"> Deals |
| P [9045] <a> Explore Deals | 100% | 100% | 100% | [9045] <a> Explore Deals |
| P [9433] <a> More Deals | 100% | 100% | 100% | [9433] <a> More Deals |
| P [9586] <button type="button"> Brands | 100% | 100% | 100% | [9586] <button type="button"> Brands |
| P [9600] <a> Explore Brands | 100% | 100% | 100% | [9600] <a> Explore Brands |
| ★P [108] <a> Membership | 50% | 50% | 50% | [108] <a>… |
| (그 외 804줄 생략) |  |  |  | |

