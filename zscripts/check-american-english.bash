#!/usr/bin/env bash
# check-american-english.bash - flag British spellings in text, Markdown or source files.
#
# Usage:
#   check-american-english.bash [--allow FILE] [--exclude NAME]... TARGET...
#
# TARGET is a file or a directory. A directory is walked recursively and every text
# file under it is checked; .git, node_modules, target, build, dist, virtualenvs and
# caches are skipped, as is this script's own name. --exclude NAME (repeatable, shell
# globs allowed) skips any file or directory with that name at any depth: use it for
# a data/ tree of quoted titles whose spelling belongs to the source. --allow FILE
# lists words to ignore, one per line, case-insensitive, # starts a comment: proper
# nouns and API names a repository cannot change.
#
# Prints one finding per line as file:line:column: british -> american, a count on
# stderr, and exits
#   0  every target is clean
#   1  at least one British spelling was found
#   2  bad usage, an unreadable target, or an unreadable allow file
#
# Matching is case-insensitive and works inside snake_case identifiers, so
# analyse_data, Behaviour and COLOUR are all caught. Only the first spelling of each
# token is reported; its column is 1-based and counts bytes, as grep does.
#
# The table holds forms an American style guide rejects. Deliberately NOT flagged:
# grey (a US variant, and a matplotlib/CSS name), towards and forwards (common in US
# usage), practice, license, center, color, behavior.
#
# To extend, add one line under the wordlist marker: BRITISH AMERICAN, and append
# the word "stem" when the entry is a family - the engine then also matches the stem
# with s/es/ed/ing/er/ation/able/ist/ism/ic/ous/... and one leading prefix
# (un-, re-, dis-, mis-, non-, ...): colour covers colours and discolouration.
# Stems ending in -is/-ys do not match bare, so emphasis, analysis and hypothesis
# stay quiet while emphasise and analyse are caught.
set -euo pipefail
export LC_ALL=C

self=$(readlink -f -- "${BASH_SOURCE[0]}")
prog=${0##*/}

usage() {
    printf 'usage: %s [--allow FILE] [--exclude NAME]... TARGET...\n' "$prog" >&2
    exit 2
}

allow=""
excludes=()
targets=()
while [ "$#" -gt 0 ]; do
    case $1 in
        --allow)
            [ "$#" -ge 2 ] || usage
            allow=$2
            shift 2
            ;;
        --allow=*) allow=${1#*=}; shift ;;
        --exclude)
            [ "$#" -ge 2 ] || usage
            excludes+=("$2")
            shift 2
            ;;
        --exclude=*) excludes+=("${1#*=}"); shift ;;
        --) shift; while [ "$#" -gt 0 ]; do targets+=("$1"); shift; done ;;
        -*) usage ;;
        *) targets+=("$1"); shift ;;
    esac
done

[ "${#targets[@]}" -gt 0 ] || usage

if [ -n "$allow" ] && { [ ! -f "$allow" ] || [ ! -r "$allow" ]; }; then
    printf '%s: cannot read allow file %s\n' "$prog" "$allow" >&2
    exit 2
fi

# Directory names never worth scanning, plus this script and any --exclude.
skip=(.git .hg .svn node_modules target build dist .venv venv __pycache__
      .tox .mypy_cache .pytest_cache site-packages "$prog" "${self##*/}")
skip+=("${excludes[@]}")
prune=(-false)
for name in "${skip[@]}"; do
    prune+=(-o -name "$name")
done

files=()
for t in "${targets[@]}"; do
    if [ -d "$t" ]; then
        while IFS= read -r -d '' f; do
            if grep -Iq -m1 '' "$f"; then
                files+=("$f")
            fi
        done < <(find "$t/" \( "${prune[@]}" \) -prune -o -type f -print0)
    elif [ -f "$t" ] && [ -r "$t" ]; then
        files+=("$t")
    else
        printf '%s: cannot read %s\n' "$prog" "$t" >&2
        exit 2
    fi
done

[ "${#files[@]}" -gt 0 ] || exit 0

exec awk -v self="$self" -v allowfile="$allow" -v prog="$prog" '
BEGIN {
    ns = split("ational ability ations ation fully itism hoods able ably ally less " \
               "ness full ites ants ists ism ist ite ant ies ers ing hood ic ous ed es al ly s y e",
               sfx, " ")
    np = split("under inter anti auto multi semi post over non pre dis mis un re co", pre, " ")
    loadallow(allowfile)

    while ((getline l < self) > 0) {
        if (l == "# --- wordlist ---") { on = 1; continue }
        if (!on) continue
        sub(/#.*/, "", l)
        gsub(/^[ \t]+/, "", l)
        gsub(/[ \t]+$/, "", l)
        if (l == "") continue
        nf = split(l, parts, /[ \t]+/)
        if (nf < 2) continue
        nent++
        if (nf >= 3 && parts[3] == "stem") {
            stems[parts[1]] = parts[2]
            if (parts[1] !~ /(is|ys)$/) direct[parts[1]] = parts[2]
        } else {
            direct[parts[1]] = parts[2]
        }
    }
    close(self)
    if (nent == 0) {
        printf "%s: no wordlist found in %s\n", prog, self > "/dev/stderr"
        exit 2
    }
}

{
    off = 0
    rest = $0
    while (match(rest, /[A-Za-z]+/)) {
        tok = substr(rest, RSTART, RLENGTH)
        col = off + RSTART
        sug = american(tolower(tok), 0)
        if (sug != "") {
            printf "%s:%d:%d: %s -> %s\n", FILENAME, FNR, col, tok, smartcase(tok, sug)
            hits++
            seen[FILENAME] = 1
        }
        off += RSTART + RLENGTH - 1
        rest = substr(rest, RSTART + RLENGTH)
    }
}

END {
    if (hits > 0) {
        for (fn in seen) nfiles++
        printf "%s: %d British spelling%s in %d file%s\n", prog, hits,
               (hits == 1 ? "" : "s"), nfiles, (nfiles == 1 ? "" : "s") > "/dev/stderr"
    }
    exit (hits ? 1 : 0)
}

function loadallow(path,   l, w, n) {
    if (path == "") return
    while ((getline l < path) > 0) {
        sub(/#.*/, "", l)
        gsub(/^[ \t]+/, "", l)
        gsub(/[ \t]+$/, "", l)
        if (l == "") continue
        n = split(l, w, /[ \t]+/)
        allow[tolower(w[1])] = 1
    }
    close(path)
}

function american(w, depth,   i, s, n, cand, p, tail, mid) {
    if (w in allow) return ""
    if (w in direct) return direct[w]

    for (i = 1; i <= ns; i++) {
        s = sfx[i]
        n = length(s)
        if (length(w) > n && substr(w, length(w) - n + 1) == s) {
            cand = substr(w, 1, length(w) - n)
            if (cand in stems) return stems[cand] substr(w, length(w) - n + 1)
        }
    }

    if (depth > 0) return ""
    for (i = 1; i <= np; i++) {
        p = pre[i]
        if (length(w) > length(p) && substr(w, 1, length(p)) == p) {
            tail = substr(w, length(p) + 1)
            mid = american(tail, 1)
            if (mid != "") return p mid
        }
    }
    return ""
}

function smartcase(orig, sug) {
    if (orig == toupper(orig)) return toupper(sug)
    if (substr(orig, 1, 1) == toupper(substr(orig, 1, 1)))
        return toupper(substr(sug, 1, 1)) substr(sug, 2)
    return sug
}
' "${files[@]}"

# The shell is gone after exec above; this is data for the awk program.
# --- wordlist ---
# Direct forms: BRITISH AMERICAN. Add inflections whose ending does not follow
# the regular rules of their family.

# -re: metre/litre and their compounds
centre center
centres centers
centred centered
centring centering
centrepiece centerpiece
metre meter
metres meters
litre liter
litres liters
theatre theater
theatres theaters
fibre fiber
fibres fibers
calibre caliber
sombre somber
lustre luster
sceptre scepter
spectre specter
spectres specters
manoeuvre maneuver
manoeuvres maneuvers
manoeuvred maneuvered
manoeuvring maneuvering
kilometre kilometer
kilometres kilometers
centimetre centimeter
centimetres centimeters
millimetre millimeter
millimetres millimeters
micrometre micrometer
micrometres micrometers
nanometre nanometer
nanometres nanometers
millilitre milliliter
millilitres milliliters
centilitre centiliter
centilitres centiliters

# -ce / -se
defence defense
defences defenses
offence offense
offences offenses
pretence pretense
pretences pretenses
licence license
licences licenses
practise practice
practises practices
practised practiced
practising practicing

# -ogue
catalogue catalog
catalogues catalogs
catalogued cataloged
cataloguing cataloging
dialogue dialog
dialogues dialogs
analogue analog
analogues analogs

# whole forms with no shared ending
artefact artifact
artefacts artifacts
programme program
programmes programs
tyre tire
tyres tires
cheque check
cheques checks
kerb curb
kerbs curbs
draught draft
draughts drafts
jewellery jewelry
aluminium aluminum
gaol jail
gaols jails
storey story
storeys stories
whilst while
amongst among
amidst amid
learnt learned
spelt spelled
leant leaned
ageing aging
judgement judgment
judgements judgments
acknowledgement acknowledgment
acknowledgements acknowledgments
instalment installment
instalments installments
skilful skillful
wilful willful
marvellous marvelous
fulfil fulfill
fulfils fulfills
fulfilment fulfillment
enrol enroll
enrols enrolls
enrolment enrollment
enrolments enrollments
instil instill
instils instills

# doubled l, where US usage keeps one
modelling modeling
modelled modeled
labelling labeling
labelled labeled
travelling traveling
travelled traveled
traveller traveler
travellers travelers
signalling signaling
signalled signaled
fuelling fueling
fuelled fueled
levelling leveling
levelled leveled
cancelling canceling
cancelled canceled

# maths, chemistry
maths math
sulphate sulfate
sulphates sulfates
sulphide sulfide
sulphides sulfides

# -our family
colour color stem
flavour flavor stem
favour favor stem
honour honor stem
humour humor stem
labour labor stem
neighbour neighbor stem
behaviour behavior stem
rumour rumor stem
armour armor stem
harbour harbor stem
odour odor stem
vapour vapor stem
vigour vigor stem
savour savor stem
endeavour endeavor stem
splendour splendor stem
tumour tumor stem
valour valor stem
parlour parlor stem
clamour clamor stem
candour candor stem
ardour ardor stem
demeanour demeanor stem
rancour rancor stem
succour succor stem
enamour enamor stem
discolour discolor stem
sulphur sulfur stem

# numerics: verbs of his own field
bidiagonalis bidiagonaliz stem
canonicalis canonicaliz stem
diagonalis diagonaliz stem
discretis discretiz stem
equalis equaliz stem
factoris factoriz stem
linearis lineariz stem
monomorphis monomorphiz stem
orthogonalis orthogonaliz stem
parametris parametriz stem
rasteris rasteriz stem
symmetris symmetriz stem

# -yse verbs are listed whole: "analyses" is also the correct US noun plural
analyse analyze
analysed analyzed
analysing analyzing
analyser analyzer
analysers analyzers
catalyse catalyze
catalysed catalyzed
catalysing catalyzing
paralyse paralyze
paralysed paralyzed
paralysing paralyzing

# -ise family: the stem is the word up to the is
organis organiz stem
realis realiz stem
recognis recogniz stem
apologis apologiz stem
authoris authoriz stem
capitalis capitaliz stem
categoris categoriz stem
characteris characteriz stem
civilis civiliz stem
colonis coloniz stem
criticis criticiz stem
customis customiz stem
democratis democratiz stem
digitis digitiz stem
energis energiz stem
emphasis emphasiz stem
familiaris familiariz stem
finalis finaliz stem
formalis formaliz stem
generalis generaliz stem
globalis globaliz stem
harmonis harmoniz stem
hospitalis hospitaliz stem
hypothesis hypothesiz stem
idealis idealiz stem
immunis immuniz stem
industrialis industrializ stem
initialis initializ stem
institutionalis institutionaliz stem
internalis internaliz stem
itemis itemiz stem
jeopardis jeopardiz stem
legalis legaliz stem
localis localiz stem
marginalis marginaliz stem
materialis materializ stem
maximis maximiz stem
memoris memoriz stem
minimis minimiz stem
mobilis mobiliz stem
modernis moderniz stem
nationalis nationaliz stem
naturalis naturaliz stem
neutralis neutraliz stem
normalis normaliz stem
optimis optimiz stem
parallelis paralleliz stem
parameteris parameteriz stem
penalis penaliz stem
personalis personaliz stem
popularis populariz stem
prioritis prioritiz stem
privatis privatiz stem
publicis publiciz stem
randomis randomiz stem
rationalis rationaliz stem
sanitis sanitiz stem
serialis serializ stem
socialis socializ stem
specialis specializ stem
stabilis stabiliz stem
standardis standardiz stem
sterilis steriliz stem
stigmatis stigmatiz stem
subsidis subsidiz stem
summaris summariz stem
symbolis symboliz stem
sympathis sympathiz stem
synchronis synchroniz stem
synthesis synthesiz stem
terroris terroriz stem
theoris theoriz stem
tokenis tokeniz stem
traumatis traumatiz stem
trivialis trivializ stem
unionis unioniz stem
urbanis urbaniz stem
utilis utiliz stem
vandalis vandaliz stem
vectoris vectoriz stem
visualis visualiz stem
weaponis weaponiz stem
# --- end of wordlist ---
