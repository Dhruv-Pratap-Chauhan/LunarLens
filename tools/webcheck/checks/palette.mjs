// ⌘K opens a command palette with focus in its input; typing filters; Enter runs
// the top match; Escape closes it and restores focus.

export default async function palette(b) {
  await b.goto("/app#quick", 4500);
  await b.eval(`document.querySelector('.switcher a[data-ws="quick"]').focus()`);

  await b.key("k", ["Meta"]);
  await b.sleep(300);
  const opened = await b.eval(`(() => {
    const p = document.querySelector('.palette');
    return { open: !!p && !p.hidden, focused: document.activeElement === p?.querySelector('input'),
             dialog: p?.getAttribute('role') === 'dialog', items: p ? p.querySelectorAll('[role="option"]').length : 0 };
  })()`);

  await b.type("fusion");
  await b.sleep(200);
  const filtered = await b.eval(`[...document.querySelectorAll('.palette [role="option"]')].map((o) => o.innerText.split('\\n')[0])`);
  await b.key("Enter");
  await b.sleep(500);
  const afterEnter = await b.eval(`({ hash: location.hash, open: !document.querySelector('.palette')?.hidden })`);

  // Reopen with "/" and close with Escape: focus returns to where it was.
  await b.eval(`document.querySelector('.switcher a[data-ws="fusion"]').focus()`);
  await b.key("/");
  await b.sleep(300);
  const slashOpen = await b.eval(`!document.querySelector('.palette')?.hidden`);
  await b.shot("palette");
  await b.key("Escape");
  await b.sleep(300);
  const afterEscape = await b.eval(`({ open: !document.querySelector('.palette')?.hidden, restored: document.activeElement?.dataset?.ws === 'fusion' })`);

  const ok = opened.open && opened.focused && opened.dialog && opened.items >= 6
    && filtered.length >= 1 && /fusion/i.test(filtered[0])
    && afterEnter.hash === "#fusion" && afterEnter.open === false
    && slashOpen && afterEscape.open === false && afterEscape.restored;
  return { ok, opened, filtered, afterEnter, slashOpen, afterEscape };
}
