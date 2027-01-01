import type { BuildOptions } from '../formatters/types.js';

/** The files attached to one request, which tell the model's record what became of it. */
export interface AttachedFiles {
  readonly size: number;
  /** The request went through. */
  wentThrough(): void;
  /** The request was refused for one of them, and went through without them. */
  wereRefused(): void;
}

/**
 * What the API said of the PDFs one Membrane sent to one model, by digest of
 * their bytes. Each model has its own, as one may refuse what another takes.
 *
 * The API refuses a whole request for one bad file and doesn't say which, so
 * the files of a refused request are judged by what is known of them. One that
 * went through before isn't blamed while there is another to blame. If that
 * leaves one, it stays a note from then on. If it leaves several, they are
 * suspects, and a later request takes at most one of them, and none beside a
 * newer file that hasn't gone through yet. An older file that was never sent
 * can go beside a suspect, and is a suspect too if that request is refused. In
 * the end each goes through or is refused with no other to blame: a good file
 * comes back, and a bad one costs at least one more refused request.
 */
export class FileRefusals {
  private readonly accepted = new Set<string>();
  private readonly refused = new Set<string>();
  private readonly suspects = new Set<string>();

  /** What one build asks of this, and the files it then let in. */
  forBuild(): { attached: AttachedFiles; choice: Pick<Required<NonNullable<BuildOptions['inputFiles']>>, 'refused' | 'accept'> } {
    const attached = new Set<string>();
    let unproven: string | undefined;
    return {
      attached: {
        get size() { return attached.size; },
        wentThrough: () => this.wentThrough(attached),
        wereRefused: () => this.wereRefused(attached),
      },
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

  private wentThrough(files: ReadonlySet<string>): void {
    for (const digest of files) {
      this.accepted.add(digest);
      this.suspects.delete(digest);
    }
  }

  private wereRefused(files: ReadonlySet<string>): void {
    const unproven = [...files].filter((digest) => !this.accepted.has(digest));
    const blamed = unproven.length > 0 ? unproven : [...files];
    for (const digest of blamed) {
      this.accepted.delete(digest);
      this.suspects.delete(digest);
      (blamed.length === 1 ? this.refused : this.suspects).add(digest);
    }
  }
}
