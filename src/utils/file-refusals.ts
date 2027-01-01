import type { BuildOptions } from '../formatters/types.js';

/**
 * What the API said of the PDFs one Membrane sent to it, by digest of their
 * bytes.
 *
 * The API refuses a whole request for one bad file and doesn't say which, so
 * the files of a refused request are judged by what is known of them. One that
 * went through before isn't blamed while there is another to blame. If that
 * leaves one, it stays a note from then on. If it leaves several, they are
 * suspects, and a later request takes one of them only where it takes no other
 * file that hasn't gone through yet. So each goes through or is refused with no
 * other to blame: a good file comes back, and a bad one costs one more refused
 * request.
 */
export class FileRefusals {
  private readonly accepted = new Set<string>();
  private readonly refused = new Set<string>();
  private readonly suspects = new Set<string>();

  /** What one build asks of this, and the digests of the files it then let in. */
  forBuild(): { attached: ReadonlySet<string>; choice: Pick<Required<NonNullable<BuildOptions['inputFiles']>>, 'refused' | 'accept'> } {
    const attached = new Set<string>();
    let unproven: string | undefined;
    return {
      attached,
      choice: {
        refused: this.refused,
        accept: (digest) => {
          if (!this.accepted.has(digest)) {
            if (this.suspects.has(digest) && digest !== (unproven ?? digest)) return false;
            unproven ??= digest;
          }
          attached.add(digest);
          return true;
        },
      },
    };
  }

  /** A request with these files went through. */
  wentThrough(files: ReadonlySet<string>): void {
    for (const digest of files) {
      this.accepted.add(digest);
      this.suspects.delete(digest);
    }
  }

  /** A request with these files was refused for one of them, and went through without them. */
  wereRefused(files: ReadonlySet<string>): void {
    const unproven = [...files].filter((digest) => !this.accepted.has(digest));
    const blamed = unproven.length > 0 ? unproven : [...files];
    for (const digest of blamed) {
      this.accepted.delete(digest);
      this.suspects.delete(digest);
      (blamed.length === 1 ? this.refused : this.suspects).add(digest);
    }
  }
}
