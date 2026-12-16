import ApiStatus from "./api-status";
import ClassifierApp from "../components/ClassifierApp";

export default function Home() {
  return (
    <div className="relative">
      <div className="absolute right-5 top-[4.75rem] z-20 sm:right-8 lg:right-10">
        <ApiStatus />
      </div>
      <ClassifierApp />
    </div>
  );
}
