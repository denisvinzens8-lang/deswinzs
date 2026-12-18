---
name: dm-reply
description: Píše odpovědi na Instagram DM od dětí, rodičů a jezdců a texty pro ManyChat flow (komentář s klíčovým slovem, automatická zpráva, tlačítka). Použij, když chci odpovědět na zprávu nebo postavit DM funnel.
---

Cíl DM: z otázky udělat rezervaci lekce nebo poslání videa na rozbor. Nabídka a tón jsou v `CLAUDE.md`.

## Odpověď na zprávu
Nejdřív zařaď zprávu: cena / termín / rodič a bezpečnost / začátečník / kritika / spam. Pak napiš odpověď:
- 1 až 3 věty. Česky, tykání. Rodiče vykání, dokud si netykají sami.
- Odpověz na to, na co se ptá, a skonči **jednou** otázkou, která posune dál (věk, úroveň, trik, lokalita).
- Další krok je vždy konkrétní: termín lekce, nebo "pošli video, řeknu ti, proč ti to nejde".
- **Cena**: na webu žádné nejsou. Nevymýšlej, napiš `[CENA]` a upozorni Denise, ať doplní.
- **Kritika ("poser" a podobně)**: klidně, krátce, bez hádky. Ukaž práci, ne emoce.
- **Rodič se bojí o bezpečnost**: technika a bezpečný pád před triky, malé kroky, ochranné vybavení.

Vrať 2 varianty (kratší a osobnější) a jednu řádku, jak zprávu zařadil.

## ManyChat flow
Když chci flow, vrať ho jako kroky:
1. **Trigger**: klíčové slovo v komentáři (např. `LEKCE`, `ROZBOR`), pod kterým videem.
2. **Zpráva 1**: krátké poděkování + hodnota hned (odkaz nebo tip), max 2 věty.
3. **Tlačítka / rychlé odpovědi**: "Pro dítě", "Pro mě", "Jen se ptám".
4. **Zpráva 2** podle volby: jedna otázka (věk a úroveň), pak nabídka dalšího kroku.
5. **Předání Denisovi**: kdy flow končí a píše člověk.

Zprávy do flow piš krátké a bez AI tónu. Nevymýšlej ceny ani termíny.
