# AI VIEW nativa per iPhone (prototipo)

Un'app vera, senza browser e senza PC: i modelli girano sul telefono con **Core ML**, sul Neural Engine
dell'iPhone. Serve a misurare quanto va veloce rispetto alla pagina di test nel browser (`aiview.py bench`).

Cosa fa:

- fotocamera posteriore, con i riquadri degli **oggetti** (YOLO11 nano, oppure small come sul PC). Il modello
  vede il fotogramma a 384×640, con le sue proporzioni, come fa il PC. La pagina di test nel browser usava
  invece un quadrato 640×640, cioè circa il 40% di lavoro in più;
- **marca, modello e colore** dell'auto più grande, una volta al secondo (MobileCLIP2-S0, con le stesse frasi
  che usa il PC in `aiview/attributes.py`);
- si sceglie dove far girare i modelli: **Neural Engine**, **GPU** o **CPU**;
- in alto: FPS, millisecondi per fotogramma, capacità (quanti FPS reggerebbe il modello), temperatura e
  batteria;
- **PROVA 5 MINUTI**: misura e alla fine mostra un riepilogo da condividere.

Per ora non registra e non invia nulla: niente video salvati, niente cloud. Le targhe non ci sono ancora
(quel modello esiste solo in formato ONNX e va convertito a parte).

## Come nasce l'app (senza Mac)

A ogni push sul branch `native-ios`, GitHub Actions:

1. su Linux converte i modelli in Core ML (`native/tools/convert_models.py`), solo quando cambiano;
2. su macOS compila modelli e app **senza firma** e produce `AIViewNative.ipa`.

La prima volta servono circa 15 minuti, poi circa 5.

L'app si compila su un Mac Intel di GitHub, perché i Mac Apple Silicon sono spesso tutti occupati. A volte
la compilazione resta comunque in coda e dopo un po' GitHub la annulla («not acquired», «capacity
constraints»). Non è un errore dell'app: si rilancia da **Actions** › l'esecuzione › **Re-run failed jobs**.
In alternativa si usa **Run workflow**, scegliendo un altro Mac.

## Installarla dall'iPhone (Windows, gratis)

1. **Scarica l'app**: sul sito di GitHub, nel repository apri **Actions** › l'ultima esecuzione verde di
   **App iPhone nativa** › in fondo, **AIViewNative-ipa** (serve essere entrati su GitHub). Estrai lo zip:
   dentro c'è `AIViewNative.ipa`.
2. **Installa sul PC** [Sideloadly](https://sideloadly.io). Servono anche **iTunes e iCloud nella versione
   «web»**, dai link sulla pagina di Sideloadly: le versioni del Microsoft Store (e l'app Dispositivi Apple)
   non vanno bene, se le hai disinstallale prima.
3. **Collega l'iPhone** col cavo, sbloccalo e tocca **Autorizza**.
4. In Sideloadly **trascina l'ipa**, scrivi il tuo Apple ID e premi **Start**. La password la scrivi tu in
   Sideloadly; va bene anche un Apple ID secondario.
5. **Sull'iPhone**:
   - Impostazioni › Privacy e sicurezza › **Modalità sviluppatore**: attivala (il telefono si riavvia);
   - Impostazioni › Generali › **VPN e gestione dispositivi**: tocca il tuo Apple ID e scegli **Autorizza**.
6. Apri **AI VIEW** e consenti la fotocamera.

Con un Apple ID gratuito l'app **scade dopo 7 giorni**: rifai il passo 4 (Sideloadly può rinnovarla da solo se
il PC resta acceso con il telefono sulla stessa rete Wi-Fi). Con l'Apple Developer Program (99 €/anno) si
potrebbe usare TestFlight, senza cavo e senza scadenza settimanale.

## La prova

- La prima volta che scegli un modello e un motore, iOS lo prepara per quel chip: qualche secondo, anche
  20-30 per lo small. Le volte dopo parte subito.
- Inquadra una strada, con il telefono fermo e in verticale (da passeggero o dal balcone).
- Confronta **YOLO small (PC)** su **Neural Engine** e su **GPU**; poi **PROVA 5 MINUTI** per vedere se,
  scaldandosi, rallenta.
- Alla fine tocca il tasto di condivisione in alto a destra e incolla il riepilogo nella chat.
