// Tests ios/StripCuts.swift on the Mac, with no app or simulator. test.sh
// runs it. These stand in for the bindings' types, and count the ids read.

struct Clip {
    nonisolated(unsafe) static var idsRead = 0
    let name: String
    let startUs: Int64
    var id: String {
        Self.idsRead += 1
        return name
    }
}

struct Cut {
    let outgoingId: String
    let atUs: Int64
}

@main
enum StripCutsTest {
    static func main() {
        let count = 1_000
        let clips = (0..<count).map { Clip(name: "clip\($0)", startUs: Int64($0) * 10) }
        let cuts = (1..<count).map { Cut(outgoingId: "clip\($0 - 1)", atUs: Int64($0) * 10) }

        func hidden(_ selected: String?) -> [Int64] {
            Clip.idsRead = 0
            let shown = Set(shownCuts(cuts, on: clips, selected: selected).map(\.atUs))
            precondition(Clip.idsRead <= count, "\(Clip.idsRead) ids read for \(count) clips")
            return cuts.map(\.atUs).filter { !shown.contains($0) }
        }

        precondition(hidden(nil) == [], "nothing selected hides nothing")
        precondition(hidden("overlay") == [], "a clip on another row hides nothing")
        precondition(hidden("clip0") == [10], "the first clip has a cut only at its end")
        precondition(hidden("clip5") == [50, 60], "a clip hides the cuts at both its edges")
        precondition(hidden("clip999") == [9_990], "the last clip has a cut only at its start")
        print("strip_cuts: ok")
    }
}
