import { createHash } from 'node:crypto';
import type { BuildOptions } from '../formatters/types.js';

/**
 * What the API said of the PDFs sent to it, by digest of their bytes, for as
 * long as the process runs.
 *
 * The API refuses a whole request for one bad file and doesn't say which, so
 * the files of a refused request are judged by what is known of them. One that
 * went through before isn't blamed while there is another to blame. If that
 * leaves one, it stays a note from then on. If it leaves several, they are
 * suspects, and a later request takes one of them at a time, so that each goes
 * through or is refused with no other to blame. So a good file comes back, and
 * a bad one usually costs one more refused request.
 */
export class FileRefusals {
  private readonly accepted = new Set<string>();
  private readonly refused = new Set<string>();
  private readonly suspects = new Set<string>();

  /** `accept` for one build, and the digests of the files it let in. */
  forBuild(): { attached: ReadonlySet<string>; accept: NonNullable<NonNullable<BuildOptions['inputFiles']>['accept']> } {
    const attached = new Set<string>();
    let tried: string | undefined;
    return {
      attached,
      accept: (pdf) => {
        const digest = createHash('sha256').update(pdf).digest('hex');
        if (this.refused.has(digest)) return false;
        if (this.suspects.has(digest) && digest !== (tried ??= digest)) return false;
        attached.add(digest);
        return true;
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
