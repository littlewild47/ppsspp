# Politica de ramas del fork PPSSPP (proyecto STV)



Archivo **no versionado** a proposito: el fork no lleva documentacion propia
commiteada, para que la pila de parches quede limpia y cherry-pickeable hacia
upstream. La copia canonica de esta politica vive en el repo principal
(`docs/tareas/cerradas/f13-rendimiento-experiencia.md`, tanda D).

## 0. `stv/linea` = lo que esta horneado (desde 2026-10-01)

**`stv/linea` es la rama por defecto del fork en GitHub** y apunta SIEMPRE al commit
cuya lib corre en la ultima imagen (hoy `e4f83341` = `stv/gos2`, f117). Es el "main"
de lo nuestro. Las ramas `stv/*` de cada arco son una sola pila lineal
(`stv/gpu-escala` +102 → `stv/vma-bloques` +2 → `stv/fpscap` +1 → `stv/replay-ruta`
+20 → `stv/dante` +3 → `stv/gos2`), asi que integrar = **avanzar `stv/linea` por fast-forward**.

Al hornear una imagen con lib de PPSSPP nueva:

    git -C ppsspp-fork push origin stv/<rama-del-arco>
    git -C ppsspp-fork branch -f stv/linea <sha del .commit de la lib>   # solo si es FF
    git -C ppsspp-fork merge-base --is-ancestor <linea vieja> stv/linea   # tiene que dar 0
    git -C ppsspp-fork push origin stv/linea                              # sin --force

Si el `push` de `stv/linea` exige `--force`, algo reescribio commits horneados: parar.
`master` NO lleva nada nuestro (ver §4): es el espejo de upstream para los PRs.

## 1. La lib shippeada parte de la v2.0.2 (desde 2026-12-26)

La biblioteca que se hornea sale de `stv/linea` (ver §0). Hasta f281 la pila partía del tag `v1.20.4`; el
2026-12-26 el usuario pidió pasar a la última versión original y se fusionó `stv/linea` sobre `v2.0.2` en la
rama `stv/2.0` (arco ppsspp-2.0).

Un salto de versión invalida el banco (fps de referencia, escenas) y la caché de shaders: **se hace sólo cuando lo
pide el usuario**, midiendo la versión original, la nuestra anterior y la fusionada en la misma sesión.

## 2. La pila de `stv/gpu-escala` NO se rebasea

Los 20+ commits propios sobre el pin son la unidad de auditoria del proyecto:
cada uno tiene su medicion asociada en `docs/tareas/` y su sha citado en la
memoria del agente. Un rebase reescribe todos los shas y rompe esa trazabilidad,
ademas de arriesgar resoluciones silenciosas de conflicto en codigo caliente
(GE worker, FramebufferManagerCommon, TextureCacheCommon).

Prohibido: `rebase`, `commit --amend` sobre commits ya horneados, `push --force`.
Permitido: commits nuevos encima.

## 3. Entre saltos de versión, upstream se consume por cherry-pick

Si un fix de upstream hace falta en la lib, se trae con `git cherry-pick -x <sha>` sobre `stv/linea` y se
documenta en la tarea que lo motivó. Nada de `git merge upstream/master` suelto: un salto de versión es un arco (§1).

**Cómo se hace un salto**: rama nueva desde el tag de upstream y `git merge stv/linea` **un solo commit de fusión**
(nada de rebase: los sha citados en el repo siguen vivos). Con los dos padres, `stv/linea` avanza por fast-forward.

## 4. Los PRs a upstream salen de topic branches sobre `master`

`master` es una rama limpia que sigue a `upstream/master` por fast-forward
(remote `upstream` = https://github.com/hrydgard/ppsspp.git, `origin` =
el fork personal). Para cada PR:

    git fetch upstream master
    git fetch . upstream/master:master        # FF, falla si divergio
    git checkout -b upstream-pr/<slug> master
    git cherry-pick <sha del parche STV>      # o portar a mano
    # reescribir comentarios a ingles tecnico, sin marcas STV_*

Reglas del topic branch:

- Diff minimo: solo el fix, sin renombres ni reformateos.
- Comentarios y mensaje de commit en **ingles**; nada de `STV_*`, nombres de la
  consola ni referencias al proyecto interno.
- Un fix por rama, un PR por rama.
- No se abre PR de un parche entretejido con codigo propio (ej.: la escotilla
  del epilogo, que depende de `StvEpilogo.h`): esos se quedan locales.
- El trailer `Co-Authored-By` se decide antes de abrir el PR, no despues.

Ramas topic vigentes:

| rama | parche origen | destino |
|---|---|---|
| `upstream-pr/rotation-fix` | parche 7 (`db0df8394`) | PR |
| `upstream-pr/reload-pergame-guard` | parche 11 (`9470192b1`) | issue + PR |
| `upstream-pr/mali-stencil-r40` | stencil Mali r40+ (`d3dcde734`) | PR |

Estado 2026-09-05: las tres rebasadas sobre `upstream/master` `c1b822ad0` (los tres
bugs siguen vivos ahi). `upstream-pr/_check-all` = master + las tres, SOLO para
compilar de una vez (no se publica). Parches exportados en
`tools/ppsspp/parches/pr-check/` del repo principal; el build de prueba es
`STV_PARCHE=pr-check` sobre `PPSSPP_URL=https://github.com/hrydgard/ppsspp.git`.

## 5. Nada de `push` sin pedirlo

Excepcion autorizada por el usuario el 2026-10-01: las ramas `stv/*` HORNEADAS y
`stv/linea` se suben al hornear (§0). Vale para todo lo demas, ramas topic incluidas. El usuario decide cuando y con que cuenta se
publican, y si se abre el PR o el issue primero.
