import Image from "next/image";
import { PROFILE } from "@/lib/profile";

export function Avatar({ size = 96 }: { size?: number }) {
  if (PROFILE.photo) {
    return (
      <Image
        src={PROFILE.photo}
        alt={`Photo of ${PROFILE.name}`}
        width={size}
        height={size}
        className="rounded-full border border-border object-cover"
        style={{ width: size, height: size }}
      />
    );
  }
  const initials = PROFILE.name.split(" ").map((p) => p[0]).join("").slice(0, 2);
  return (
    <span
      className="grid place-items-center rounded-full bg-accent-soft font-semibold text-accent"
      style={{ width: size, height: size, fontSize: size / 2.8 }}
      aria-label={PROFILE.name}
    >
      {initials}
    </span>
  );
}
